import asyncio
import json
import os
import uuid

import httpx

from app import db, retrieval
from tests.conftest import headers, send


async def test_network_disconnect_cancels_request(users):
    user = users["alice"]
    async with httpx.AsyncClient(base_url="http://api:8080", timeout=30) as client:
        conversation = (await client.post("/conversations", headers=headers(user))).json()["conversation_id"]
        body = {"conversation_id": conversation, "text": "Проверь фактический тариф", "idempotency_key": uuid.uuid4().hex}
        async with client.stream("POST", "/messages", headers=headers(user), json=body) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    request_id = json.loads(line[6:])["request_id"]
                    break
        for _ in range(50):
            result = (await client.get("/requests/" + request_id, headers=headers(user))).json()
            if result["status"] != "running":
                break
            await asyncio.sleep(0.1)
        assert result["status"] == "cancelled", result
        assert (await client.get("/conversations/" + conversation, headers=headers(user))).json() == []


async def test_switch_and_rollback_preserve_history(client, users, scripted_model):
    admin = {"Authorization": "Bearer " + os.environ["ADMIN_TOKEN"]}
    user = users["alice"]
    conversation = (await client.post("/conversations", headers=headers(user))).json()["conversation_id"]
    ids = []
    try:
        for name in ("baseline", "candidate", "baseline"):
            response = await client.post("/admin/config/" + name, headers=admin)
            assert response.status_code == 200
            _, events, _ = await send(client, user, "Проверь правила загрузки", conversation)
            assert events[-1]["state"] == "completed"
            row = await db.one("SELECT config FROM app.requests WHERE id=%s", (events[0]["request_id"],))
            assert row["config"]["name"] == name
            ids.append(events[0]["request_id"])
        history = (await client.get("/conversations/" + conversation, headers=headers(user))).json()
        assert len(history) == 6 and len(set(ids)) == 3
    finally:
        await client.post("/admin/config/baseline", headers=admin)


async def test_document_update_replaces_current_chunks(client, users):
    user = users["alice"]
    admin = {"Authorization": "Bearer " + os.environ["ADMIN_TOKEN"]}
    path = f"/admin/documents/{user.namespace}/upload_limits"
    response = await client.put(path, headers=admin, json={
        "version": 3, "title": "Новая тестовая политика загрузки", "text": "В тестовой политике Team разрешает файл до 2048 МиБ.",
        "scope": "public", "tenant_id": None, "source_kind": "manual"})
    assert response.status_code == 200, response.text
    first = await db.one("SELECT count(*) AS n FROM app.chunks WHERE namespace=%s AND document_id='upload_limits'", (user.namespace,))
    await retrieval.index_documents(user.namespace)
    second = await db.one("SELECT count(*) AS n FROM app.chunks WHERE namespace=%s AND document_id='upload_limits'", (user.namespace,))
    assert first == second
    documents = await retrieval.search(user, "Новый лимит загрузки Team", 100)
    upload = [doc for doc in documents if doc["document_id"] == "upload_limits"]
    assert upload and all(doc["version"] == 3 and "2048" in doc["text"] for doc in upload)
