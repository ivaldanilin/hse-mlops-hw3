import asyncio
import json
import uuid

import httpx
import pytest

from app import agent, db, llm, store
from app.contracts import MessageInput
from app.observability import Recorder
from app.settings import configuration
from tests.conftest import headers, send


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_provider_retries_before_stream(monkeypatch, status):
    original_client = httpx.AsyncClient
    calls = []
    def respond(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(status, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"tool": "finish", "arguments": {}})}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kwargs: original_client(**kwargs, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(llm, "token_count", lambda *args: 10)
    record = Recorder(uuid.uuid4())
    result = await llm.LLM(configuration("baseline"), record).plan([{"role": "user", "content": "Hello"}], [])
    assert result["tool_calls"] == [] and len(calls) == 2
    assert record.metrics["retries"] == 1 and record.metrics["llm_calls"] == 2


@pytest.mark.parametrize("error_type", [httpx.ReadError, asyncio.CancelledError])
async def test_stream_failure_does_not_regenerate(monkeypatch, error_type):
    original_client = httpx.AsyncClient
    calls = []
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"First"}}]}\n\n'
            raise error_type("Injected interruption")
    def respond(request):
        calls.append(request)
        return httpx.Response(200, stream=BrokenStream())
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kwargs: original_client(**kwargs, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(llm, "token_count", lambda *args: 10)
    record = Recorder(uuid.uuid4())
    parts = []
    with pytest.raises(error_type):
        async for part in llm.LLM(configuration("baseline"), record).stream([{"role": "user", "content": "Hello"}]):
            parts.append(part)
    assert parts == ["First"] and len(calls) == 1 and record.metrics["retries"] == 0
    assert record.metrics["usage_complete"] is False


async def test_budgets_reject_before_provider(monkeypatch):
    monkeypatch.setattr(llm, "token_count", lambda *args: 6001)
    record = Recorder(uuid.uuid4())
    model = llm.LLM(configuration("baseline"), record)
    with pytest.raises(llm.LimitReached, match="context_tokens"):
        await model.plan([{"role": "user", "content": "long"}], [])
    assert record.metrics["llm_calls"] == 0


async def test_provider_timeout_has_bounded_retries(monkeypatch):
    original_client = httpx.AsyncClient
    calls = []
    def respond(request):
        calls.append(request)
        raise httpx.ReadTimeout("Injected model timeout")
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kwargs: original_client(**kwargs, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(llm, "token_count", lambda *args: 10)
    recorder = Recorder(uuid.uuid4())
    with pytest.raises(httpx.ReadTimeout):
        await llm.LLM(configuration("baseline"), recorder).plan([{"role": "user", "content": "Hello"}], [])
    assert len(calls) == 3 and recorder.metrics["retries"] == 2


async def test_parallel_conversation_requests(client, users):
    user = users["alice"]
    conv = (await client.post("/conversations", headers=headers(user))).json()["conversation_id"]
    cfg = configuration("baseline")
    first = MessageInput(conversation_id=conv, text="one", idempotency_key="one")
    row, _ = await store.begin_request(user, first, cfg)
    response = await client.post("/messages", headers=headers(user), json={**first.model_dump(mode="json"), "idempotency_key": "two"})
    assert response.status_code == 409
    other = (await client.post("/conversations", headers=headers(user))).json()["conversation_id"]
    second, _ = await store.begin_request(user, MessageInput(conversation_id=other, text="two", idempotency_key="two"), cfg)
    for request in (row, second):
        await store.finish_request(request, "cancelled", "partial", Recorder(request["id"]))
        assert await store.history(request["conversation_id"], 10) == []


async def test_repeated_tool_stops_agent(client, users, scripted_model):
    scripted_model[:] = [("get_account", {}), ("get_account", {})]
    _, events, body = await send(client, users["alice"])
    assert events[-1]["state"] == "error"
    assert events[-1]["metrics"]["limit"] == "repeated_tool"
    assert (await client.get("/conversations/" + body["conversation_id"], headers=headers(users["alice"]))).json() == []


async def test_vector_failure_is_not_a_successful_answer(client, users, scripted_model):
    user = users["alice"]
    await db.query("INSERT INTO app.faults VALUES (%s,'vector_unavailable',1)", (user.namespace,))
    _, events, body = await send(client, user)
    assert events[-1]["state"] == "error"
    assert not any("text" in event for event in events)
    assert events[-1]["metrics"]["ttft_seconds"] is None
