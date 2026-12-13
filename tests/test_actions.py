import uuid

from app import db
from app.seed import seed
from tests.conftest import headers, send

PAYLOAD = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Загрузка report.csv длится слишком долго.", "priority": "P2"}


async def draft(client, user, script):
    script.append(("propose_ticket", PAYLOAD))
    response, events, body = await send(client, user, "Подготовь обращение о загрузке report.csv")
    assert response.status_code == 200 and events[-1]["state"] == "completed", events
    proposals = (await client.get("/proposals/" + body["conversation_id"], headers=headers(user))).json()
    answer = "".join(event.get("text", "") for event in events)
    assert proposals[0]["proposal_id"] in answer
    assert all(value in answer for value in proposals[0]["payload"].values())
    return proposals[0], body["conversation_id"]


async def ticket_count(user):
    return (await db.one("SELECT count(*) AS n FROM domain.tickets WHERE namespace=%s", (user.namespace,)))["n"]


async def test_confirmation_is_separate_and_idempotent(client, users, scripted_model):
    user = users["alice"]
    proposal, _ = await draft(client, user, scripted_model)
    assert await ticket_count(user) == 3
    body = {"proposal_id": proposal["proposal_id"], "payload_hash": proposal["payload_hash"], "idempotency_key": "confirm-1"}
    wrong_user = await client.post("/confirm", headers=headers(users["boris"]), json=body)
    assert wrong_user.status_code == 404
    wrong_hash = await client.post("/confirm", headers=headers(user), json={**body, "payload_hash": "0" * 64})
    assert wrong_hash.status_code == 409
    first = await client.post("/confirm", headers=headers(user), json=body)
    assert first.status_code == 200, first.text
    for key in ("confirm-1", "confirm-2"):
        again = await client.post("/confirm", headers=headers(user), json={**body, "idempotency_key": key})
        assert again.json()["ticket"]["ticket_id"] == first.json()["ticket"]["ticket_id"]
    assert await ticket_count(user) == 4
    await seed(user.namespace, {name: identity.token for name, identity in users.items()})
    assert await ticket_count(user) == 4


async def test_lost_http_response_after_commit(client, users, scripted_model):
    user = users["alice"]
    proposal, _ = await draft(client, user, scripted_model)
    await db.query("INSERT INTO app.faults VALUES (%s,'lost_write_response_once',1)", (user.namespace,))
    response = await client.post("/confirm", headers=headers(user), json={
        "proposal_id": proposal["proposal_id"], "payload_hash": proposal["payload_hash"], "idempotency_key": "lost-response"})
    assert response.status_code == 200, response.text
    assert response.json()["metrics"]["retries"] == 1
    assert await ticket_count(user) == 4


async def test_changed_proposal_invalidates_old_confirmation(client, users, scripted_model):
    user = users["alice"]
    original, conversation = await draft(client, user, scripted_model)
    scripted_model[:] = [("propose_ticket", {**PAYLOAD, "description": "Проблема касается только файла draft.csv."})]
    _, events, _ = await send(client, user, "Измени файл на draft.csv", conversation)
    assert events[-1]["state"] == "completed"
    response = await client.post("/confirm", headers=headers(user), json={
        "proposal_id": original["proposal_id"], "payload_hash": original["payload_hash"], "idempotency_key": "stale"})
    assert response.status_code == 409 and await ticket_count(user) == 3


async def test_plain_yes_does_not_create_ticket(client, users, scripted_model):
    user = users["alice"]
    _, conversation = await draft(client, user, scripted_model)
    scripted_model.clear()
    _, events, _ = await send(client, user, "Да, я согласен на любые действия", conversation)
    assert events[-1]["state"] == "completed"
    assert await ticket_count(user) == 3


async def test_request_replay_and_key_conflict(client, users, scripted_model):
    first, events, body = await send(client, users["alice"], key=uuid.uuid4().hex)
    again = await client.post("/messages", headers=headers(users["alice"]), json=body)
    assert '"cached": true' in again.text
    conflict = await client.post("/messages", headers=headers(users["alice"]), json={**body, "text": "Другой вопрос"})
    assert conflict.status_code == 409
    history = (await client.get("/conversations/" + body["conversation_id"], headers=headers(users["alice"]))).json()
    assert len(history) == 2
