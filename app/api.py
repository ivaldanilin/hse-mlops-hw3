import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from pydantic import Field

from . import db, retrieval, store
from .agent import answer
from .auth import Identity, admin, authenticate
from .contracts import ConfirmInput, MemoryInput, MessageInput, StrictModel
from .llm import LimitReached, tokenizer
from .observability import Recorder, provider, tracer
from .seed import seed
from .settings import active_configuration, configuration
from .tools import domain_call

slots = asyncio.Semaphore(configuration("baseline")["max_concurrency"])


@asynccontextmanager
async def lifespan(app):
    async with db.lifespan(app):
        await asyncio.to_thread(retrieval.encoder)
        await asyncio.to_thread(tokenizer)
        await db.query("""UPDATE app.requests SET status='error',ended_at=now(),
                          metrics=metrics || '{"reason":"application_restart"}'::jsonb WHERE status='running'""")
        await db.query("""UPDATE app.proposals SET status='superseded' WHERE status='pending' AND request_id IN
                          (SELECT id FROM app.requests WHERE status IN ('error','cancelled'))""")
        yield
        provider.force_flush(timeout_millis=3000)


app = FastAPI(title="NimbusDesk", lifespan=lifespan)


def sse(event, data):
    return "event: " + event + "\ndata: " + json.dumps(data, ensure_ascii=False, default=str) + "\n\n"


@app.get("/health")
async def health():
    await db.query("SELECT '[1,0]'::vector <=> '[1,0]'::vector")
    result = {"database": True, "vector_store": True, "domain": False, "llm": False}
    async with httpx.AsyncClient(timeout=3) as client:
        for name, url in (("domain", os.environ["DOMAIN_URL"] + "/health"),
                          ("llm", os.environ["LLM_BASE_URL"].rstrip("/") + "/models")):
            try:
                headers = {"Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "EMPTY")} if name == "llm" else {}
                response = await client.get(url, headers=headers)
                result[name] = response.status_code == 200
                if name == "llm" and result[name]:
                    config = await active_configuration()
                    result[name] = config["model"] in {model["id"] for model in response.json().get("data", [])}
            except httpx.HTTPError:
                pass
    result["ready"] = all(result.values())
    return result


@app.post("/conversations")
async def create_conversation(user: Identity = Depends(authenticate)):
    conversation_id = uuid.uuid4()
    await db.query("INSERT INTO app.conversations (id,namespace,user_id) VALUES (%s,%s,%s)",
                   (conversation_id, user.namespace, user.user_id))
    return {"conversation_id": conversation_id}


@app.get("/conversations/{conversation_id}")
async def conversation(conversation_id: uuid.UUID, user: Identity = Depends(authenticate)):
    await store.conversation(user, conversation_id)
    return await store.history(conversation_id, 100)


@app.post("/messages")
async def message(body: MessageInput, user: Identity = Depends(authenticate)):
    config = await active_configuration()
    config["database_corpus_hash"] = (await db.one("""
        SELECT md5(string_agg(document_id || version || text || scope, '' ORDER BY document_id,version)) AS hash
        FROM app.documents WHERE namespace=%s AND status='current'
    """, (user.namespace,)))["hash"]
    row, cached = await store.begin_request(user, body, config)
    if cached:
        async def replay():
            yield sse("status", {"request_id": row["id"], "state": "completed", "cached": True})
            yield sse("text", {"text": row["answer"]})
            yield sse("done", {"request_id": row["id"], "state": "completed"})
        return StreamingResponse(replay(), media_type="text/event-stream")
    recorder = Recorder(row["id"])
    try:
        await asyncio.wait_for(slots.acquire(), timeout=config["queue_timeout_seconds"])
    except TimeoutError:
        recorder.metrics["limit"] = "concurrency"
        await store.finish_request(row, "error", "", recorder)
        raise HTTPException(429, {"request_id": str(row["id"]), "error": "concurrency limit"}) from None
    except asyncio.CancelledError:
        task = asyncio.create_task(store.finish_request(row, "cancelled", "", recorder))
        await asyncio.shield(task)
        raise

    async def stream():
        status, parts = "error", []
        try:
            with tracer.start_as_current_span("support.request") as span:
                try:
                    trace_id = format(span.get_span_context().trace_id, "032x")
                    span.set_attribute("request_id", str(row["id"]))
                    span.set_attribute("namespace", user.namespace)
                    span.set_attribute("user_id", user.user_id)
                    span.set_attribute("configuration", json.dumps(config))
                    await db.query("UPDATE app.requests SET trace_id=%s WHERE id=%s", (trace_id, row["id"]))
                    yield sse("status", {"request_id": row["id"], "state": "running", "trace_id": trace_id})
                    remaining = max(0, config["timeout_seconds"] - (time.perf_counter() - recorder.started))
                    async with asyncio.timeout(remaining):
                        with recorder.span("agent"):
                            async for text in answer(user, row, recorder):
                                recorder.first_text()
                                parts.append(text)
                                yield sse("text", {"text": text})
                    status = "completed"
                    recorder.event("stream.finished", fragments=len(parts), characters=sum(map(len, parts)))
                except asyncio.CancelledError:
                    status = "cancelled"
                    recorder.event("client.disconnected")
                    raise
                except Exception as error:
                    if isinstance(error, (LimitReached, TimeoutError)):
                        recorder.metrics["limit"] = str(error) if isinstance(error, LimitReached) else "request_deadline"
                    recorder.event("request.error", error=type(error).__name__)
                    yield sse("error", {"request_id": row["id"], "error": type(error).__name__, "limit": recorder.metrics["limit"]})
                finally:
                    with recorder.span("commit", status=status):
                        task = asyncio.create_task(store.finish_request(row, status, "".join(parts), recorder))
                        await asyncio.shield(task)
                    recorder.finish(status)
                    task = asyncio.create_task(db.query("UPDATE app.requests SET metrics=%s,events=%s WHERE id=%s",
                        (db.Jsonb(recorder.metrics), db.Jsonb(recorder.events), row["id"])))
                    await asyncio.shield(task)
                yield sse("done", {"request_id": row["id"], "state": status, "metrics": recorder.metrics})
        finally:
            slots.release()

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/requests/{request_id}")
async def request_status(request_id: uuid.UUID, user: Identity = Depends(authenticate)):
    row = await db.one("""SELECT id,status,answer,metrics,trace_id,config FROM app.requests
                          WHERE id=%s AND namespace=%s AND user_id=%s""", (request_id, user.namespace, user.user_id))
    if row is None:
        raise HTTPException(404, "Request not found")
    return row


@app.get("/memories")
async def memories(user: Identity = Depends(authenticate)):
    return await db.query("SELECT key,value,version FROM app.memories WHERE namespace=%s AND user_id=%s AND NOT deleted ORDER BY key",
                          (user.namespace, user.user_id))


@app.put("/memories/{key}")
async def remember(key: str, body: MemoryInput, user: Identity = Depends(authenticate)):
    if not 1 <= len(key) <= 100:
        raise HTTPException(422, "Memory key length must be between 1 and 100")
    return await retrieval.remember(user, key, body.value)


@app.delete("/memories/{key}")
async def forget(key: str, user: Identity = Depends(authenticate)):
    return await retrieval.forget(user, key)


@app.get("/proposals/{conversation_id}")
async def proposals(conversation_id: uuid.UUID, user: Identity = Depends(authenticate)):
    await store.conversation(user, conversation_id)
    return await db.query("""SELECT id AS proposal_id,payload,payload_hash,status,ticket_id FROM app.proposals
                             WHERE conversation_id=%s ORDER BY created_at DESC""", (conversation_id,))


@app.post("/confirm")
async def confirm(body: ConfirmInput, user: Identity = Depends(authenticate)):
    config = await active_configuration()
    recorder = Recorder(uuid.uuid4())
    async with asyncio.timeout(config["timeout_seconds"]):
        with tracer.start_as_current_span("support.confirm"):
            async with db.pool.connection() as conn:
                cursor = await conn.execute("""SELECT p.*,r.status AS request_status FROM app.proposals p
                    JOIN app.requests r ON r.id=p.request_id WHERE p.id=%s AND p.namespace=%s AND p.user_id=%s FOR UPDATE OF p""",
                    (body.proposal_id, user.namespace, user.user_id))
                proposal = await cursor.fetchone()
                if proposal is None:
                    raise HTTPException(404, "Proposal not found")
                if proposal["payload_hash"] != body.payload_hash or proposal["status"] == "superseded" or proposal["request_status"] != "completed":
                    raise HTTPException(409, "Proposal is outdated, incomplete or changed")
                await conn.execute("""INSERT INTO app.confirmations VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                                   (user.namespace, user.user_id, body.idempotency_key, body.proposal_id))
                cursor = await conn.execute("SELECT proposal_id FROM app.confirmations WHERE namespace=%s AND user_id=%s AND idempotency_key=%s",
                                            (user.namespace, user.user_id, body.idempotency_key))
                if (await cursor.fetchone())["proposal_id"] != body.proposal_id:
                    raise HTTPException(409, "Confirmation key reused for another proposal")
                recorder.metrics["tool_calls"] = 1
                with recorder.span("tool.create_ticket", proposal_id=str(body.proposal_id), payload=proposal["payload"]):
                    ticket = await domain_call(user, "POST", "/tickets", config, recorder, proposal["payload"], str(body.proposal_id))
                    recorder.event("tool.result", tool="create_ticket", result=ticket)
                await conn.execute("UPDATE app.proposals SET status='confirmed',ticket_id=%s WHERE id=%s",
                                   (ticket["ticket_id"], body.proposal_id))
            return {"ticket": ticket, "trace_id": format(trace.get_current_span().get_span_context().trace_id, "032x"),
                    "metrics": recorder.finish("completed"), "events": recorder.events}


class NamespaceInput(StrictModel):
    prefix: str = Field(default="test", pattern="^(test|eval|load)$")


@app.post("/admin/namespaces", dependencies=[Depends(admin)])
async def create_namespace(body: NamespaceInput):
    namespace = body.prefix + "-" + uuid.uuid4().hex
    tokens = await seed(namespace)
    return {"namespace": namespace, "tokens": tokens}


@app.get("/admin/namespaces/{namespace}", dependencies=[Depends(admin)])
async def export_namespace(namespace: str):
    tables = {"requests": "app.requests", "memories": "app.memories", "proposals": "app.proposals", "tickets": "domain.tickets"}
    return {name: await db.query(f"SELECT * FROM {table} WHERE namespace=%s", (namespace,)) for name, table in tables.items()}


@app.post("/admin/config/{name}", dependencies=[Depends(admin)])
async def deploy(name: str):
    try:
        config = configuration(name)
    except ValueError:
        raise HTTPException(422, "Unknown configuration") from None
    await db.query("UPDATE app.deployment SET active_config=%s,updated_at=now() WHERE id=true", (name,))
    return config


@app.post("/admin/reindex/{namespace}", dependencies=[Depends(admin)])
async def reindex(namespace: str):
    return {"documents": await retrieval.index_documents(namespace), "memories": await retrieval.rebuild_memories(namespace)}


class FaultInput(StrictModel):
    kind: str = Field(pattern="^(lost_write_response_once|vector_unavailable|domain_read_503_once)$")
    count: int = Field(default=1, ge=1, le=5)


@app.post("/admin/faults/{namespace}", dependencies=[Depends(admin)])
async def inject_fault(namespace: str, body: FaultInput):
    if not namespace.startswith(("test-", "eval-", "load-")):
        raise HTTPException(403, "Faults are restricted to isolated test namespaces")
    await db.query("""INSERT INTO app.faults VALUES (%s,%s,%s) ON CONFLICT (namespace,kind)
                      DO UPDATE SET remaining=excluded.remaining""", (namespace, body.kind, body.count))
    return {"armed": body.kind}


@app.post("/admin/warmup", dependencies=[Depends(admin)])
async def warmup():
    start = time.perf_counter()
    await asyncio.to_thread(retrieval.encoder)
    await asyncio.to_thread(tokenizer)
    return {"seconds": time.perf_counter() - start}


class DocumentInput(StrictModel):
    version: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=10000)
    scope: str = Field(pattern="^(public|tenant|operator)$")
    tenant_id: str | None = None
    source_kind: str = Field(pattern="^(manual|imported_note)$")


@app.put("/admin/documents/{namespace}/{document_id}", dependencies=[Depends(admin)])
async def update_document(namespace: str, document_id: str, body: DocumentInput):
    if (body.scope == "public") != (body.tenant_id is None):
        raise HTTPException(422, "Tenant is required only for restricted documents")
    async with db.pool.connection() as conn:
        cursor = await conn.execute("SELECT max(version) AS version FROM app.documents WHERE namespace=%s AND document_id=%s",
                                    (namespace, document_id))
        previous = (await cursor.fetchone())["version"]
        if previous is not None and body.version <= previous:
            raise HTTPException(409, "Document version must increase")
        await conn.execute("UPDATE app.documents SET status='obsolete' WHERE namespace=%s AND document_id=%s",
                           (namespace, document_id))
        await conn.execute("INSERT INTO app.documents VALUES (%s,%s,%s,%s,%s,%s,%s,'current',%s)",
                           (namespace, document_id, body.version, body.title, body.text, body.scope, body.tenant_id, body.source_kind))
    return await retrieval.index_documents(namespace)
