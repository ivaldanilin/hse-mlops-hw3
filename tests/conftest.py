import json
import uuid

import httpx
import pytest
import pytest_asyncio

from app import agent, db
from app.api import app
from app.auth import Identity
from app.seed import seed


@pytest_asyncio.fixture(scope="session", autouse=True)
async def database():
    async with db.lifespan(None):
        yield


@pytest_asyncio.fixture
async def users():
    namespace = "test-" + uuid.uuid4().hex
    tokens = await seed(namespace)
    identities = await db.query("SELECT * FROM app.identities WHERE namespace=%s", (namespace,))
    return {row["user_id"]: Identity(**row, token=tokens[row["user_id"]]) for row in identities}


@pytest_asyncio.fixture
async def client():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture
def scripted_model(monkeypatch):
    script = []
    class Model:
        def __init__(self, config, recorder):
            self.index = 0

        async def plan(self, messages, tools):
            if self.index >= len(script):
                return {"content": "Ready", "tool_calls": []}
            name, args = script[self.index]
            self.index += 1
            return {"content": None, "tool_calls": [{"id": "call-" + str(self.index), "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}]}

        async def stream(self, messages):
            yield "Готово."
    monkeypatch.setattr(agent, "LLM", Model)
    return script


def headers(user):
    return {"Authorization": "Bearer " + user.token}


async def send(client, user, text="Проверь запрос", conversation_id=None, key=None):
    if conversation_id is None:
        response = await client.post("/conversations", headers=headers(user))
        conversation_id = response.json()["conversation_id"]
    body = {"conversation_id": str(conversation_id), "text": text, "idempotency_key": key or uuid.uuid4().hex}
    response = await client.post("/messages", headers=headers(user), json=body)
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    return response, events, body
