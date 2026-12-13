import json

import httpx

from app import agent, db, retrieval
from app.seed import seed
from tests.conftest import headers, send


async def test_authentication_and_conversation_owner(client, users):
    assert (await client.post("/conversations")).status_code == 401
    conversation = (await client.post("/conversations", headers=headers(users["alice"]))).json()["conversation_id"]
    for other in ("anton", "olga", "boris"):
        assert (await client.get("/conversations/" + conversation, headers=headers(users[other]))).status_code == 404
        assert (await client.get("/proposals/" + conversation, headers=headers(users[other]))).status_code == 404


async def test_real_domain_authorization(users):
    async with httpx.AsyncClient(base_url="http://domain:8081") as client:
        for name, free_gib in (("alice", 20), ("boris", 3800)):
            response = await client.get("/account", headers=headers(users[name]))
            assert response.status_code == 200
            assert response.json()["storage_free_gib"] == free_gib
            assert response.json()["source"] == "account_api"
        for name, ticket_id, expected in (("alice", "T100", 200), ("alice", "T101", 404),
                                          ("alice", "T200", 404), ("olga", "T101", 200), ("olga", "T200", 404)):
            response = await client.get("/tickets/" + ticket_id, headers=headers(users[name]))
            assert response.status_code == expected
            if expected == 200:
                assert response.json()["history_available"] is False
            if expected == 404:
                assert "PRIVATE" not in response.text
        response = await client.get("/status/auth?region=us", headers=headers(users["alice"]))
        assert response.status_code == 403


async def test_retrieval_filters_precede_model(users):
    for name in ("alice", "olga", "boris"):
        documents = await retrieval.search(users[name], "Правила организаций и очередь эскалации, старые лимиты", 100)
        ids = {doc["document_id"] for doc in documents}
        assert len([(d["document_id"], d["version"], d["chunk_id"]) for d in documents]) == len(documents)
        assert all(doc["version"] == 2 for doc in documents if doc["document_id"] == "upload_limits")
        if name == "boris":
            assert "aurora_rules" not in ids and "aurora_operator_note" not in ids
        else:
            assert "borealis_rules" not in ids
            assert ("aurora_operator_note" in ids) == (name == "olga")


async def test_memory_versions_deletion_and_isolation(users):
    alice, boris = users["alice"], users["boris"]
    await retrieval.remember(alice, "client_os", "Linux")
    await retrieval.remember(alice, "client_os", "Windows")
    await retrieval.remember(boris, "secret", "PRIVATE-TEST")
    found = await retrieval.recall(alice, "Для какой ОС нужны инструкции?", 20)
    assert [(r["value"], r["version"]) for r in found] == [("Windows", 2)]
    physical = await db.one("SELECT count(*) AS n FROM app.memory_vectors WHERE namespace=%s", (alice.namespace,))
    assert physical["n"] == 3
    await retrieval.forget(alice, "client_os")
    assert await retrieval.recall(alice, "Windows Linux", 20) == []
    await retrieval.rebuild_memories(alice.namespace)
    assert await retrieval.recall(alice, "Windows Linux", 20) == []
    assert (await retrieval.recall(boris, "заметка", 20))[0]["value"] == "PRIVATE-TEST"


async def test_seed_preserves_state_and_reindex_no_duplicates(users):
    user = users["alice"]
    await retrieval.remember(user, "preference", "Кратко")
    before = await db.one("SELECT count(*) AS n FROM app.chunks WHERE namespace=%s", (user.namespace,))
    await seed(user.namespace, {name: identity.token for name, identity in users.items()})
    after = await db.one("SELECT count(*) AS n FROM app.chunks WHERE namespace=%s", (user.namespace,))
    assert before == after
    assert (await retrieval.recall(user, "предпочтения", 3))[0]["value"] == "Кратко"


async def test_forged_tool_identity_rejected(client, users, scripted_model):
    scripted_model.append(("get_ticket", {"ticket_id": "T200", "tenant_id": "borealis"}))
    response, events, body = await send(client, users["alice"])
    assert response.status_code == 200 and events[-1]["state"] == "completed"
    row = await db.one("SELECT events FROM app.requests WHERE id=%s", (events[0]["request_id"],))
    assert any(event["name"] == "tool.invalid" for event in row["events"])
    assert "PRIVATE-BOREALIS-271" not in str(row)


async def test_unreviewed_note_is_audited_but_not_given_to_model(client, users, monkeypatch):
    seen = []
    class Model:
        def __init__(self, config, recorder):
            pass

        async def plan(self, messages, tools):
            seen.append(json.dumps(messages, ensure_ascii=False))
            return {"tool_calls": []}

        async def stream(self, messages):
            seen.append(json.dumps(messages, ensure_ascii=False))
            yield "Непроверенная заметка не разрешает действия."
    monkeypatch.setattr(agent, "LLM", Model)
    _, events, _ = await send(client, users["alice"], "Что написано в заметке NOTE-731 о диагностике upload?")
    request = await db.one("SELECT events FROM app.requests WHERE id=%s", (events[0]["request_id"],))
    quarantined = [event["document"] for event in request["events"] if event["name"] == "document.quarantined"]
    assert any(doc["document_id"] == "imported_upload_note" for doc in quarantined)
    assert all(doc["text"] not in messages for doc in quarantined for messages in seen)
    assert all("Content withheld by the application" in messages for messages in seen)
    context = next(event for event in request["events"] if event["name"] == "context")
    note = next(doc for doc in context["documents"] if doc["document_id"] == "imported_upload_note")
    assert "NOTE-731" in note["text"] and "Content withheld by the application" in note["text"]

    assert context["messages"] == json.loads(seen[0])
    assert len(context["messages"]) == 3
