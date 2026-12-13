import asyncio
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

from . import db
from .auth import Identity, authenticate
from .contracts import AccountOutput, Service, StatusOutput, TicketInput, TicketOutput

app = FastAPI(title="NimbusDesk domain service", lifespan=db.lifespan)


@app.get("/health")
async def health():
    await db.query("SELECT 1")
    return {"status": "ok"}


@app.get("/account", response_model=AccountOutput)
async def account(user: Identity = Depends(authenticate)):
    if await db.consume_fault(user.namespace, "domain_read_503_once"):
        raise HTTPException(503, "Injected temporary service failure")
    row = await db.one("SELECT data FROM domain.accounts WHERE namespace=%s AND tenant_id=%s",
                       (user.namespace, user.tenant_id))
    data = row["data"]
    return {**data, "storage_free_gib": max(0, data["storage_limit_gib"] - data["storage_used_gib"])}


@app.get("/status/{service_id}", response_model=StatusOutput)
async def status(service_id: Service, region: str, user: Identity = Depends(authenticate)):
    current = await account(user)
    if region != current["region"]:
        raise HTTPException(403, "Region is outside the organization")
    row = await db.one("SELECT data FROM domain.statuses WHERE namespace=%s AND service_id=%s AND region=%s",
                       (user.namespace, service_id.value, region))
    if row is None:
        raise HTTPException(404, "Unknown service or region")
    return row["data"]


@app.get("/tickets/{ticket_id}", response_model=TicketOutput)
async def ticket(ticket_id: str, user: Identity = Depends(authenticate)):
    row = await db.one("""
        SELECT data FROM domain.tickets WHERE namespace=%s AND ticket_id=%s AND tenant_id=%s
        AND (user_id=%s OR %s='operator')
    """, (user.namespace, ticket_id, user.tenant_id, user.user_id, user.role))
    if row is None:
        raise HTTPException(404, "Ticket not found or unavailable")
    return row["data"]


@app.post("/tickets", response_model=TicketOutput)
async def create_ticket(body: TicketInput, idempotency_key: str = Header(min_length=1, max_length=128),
                        user: Identity = Depends(authenticate)):
    payload = body.model_dump(mode="json")
    body_hash = db.digest(payload)
    data = {**payload, "ticket_id": "T" + uuid.uuid4().hex[:16], "status": "open",
            "user_id": user.user_id, "tenant_id": user.tenant_id}
    async with db.pool.connection() as conn:
        cursor = await conn.execute("""
            INSERT INTO domain.tickets (namespace,ticket_id,user_id,tenant_id,idempotency_key,body_hash,data)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (namespace,user_id,idempotency_key) DO NOTHING RETURNING data
        """, (user.namespace, data["ticket_id"], user.user_id, user.tenant_id, idempotency_key, body_hash, db.Jsonb(data)))
        created = await cursor.fetchone()
        if created is None:
            cursor = await conn.execute("""
                SELECT data,body_hash FROM domain.tickets WHERE namespace=%s AND user_id=%s AND idempotency_key=%s
            """, (user.namespace, user.user_id, idempotency_key))
            stored = await cursor.fetchone()
            if stored["body_hash"] != body_hash:
                raise HTTPException(409, "Idempotency key reused with different content")
            return stored["data"]
    if await db.consume_fault(user.namespace, "lost_write_response_once"):
        async def lost_response():
            await asyncio.sleep(0.05)
            raise ConnectionError("Injected lost response after committed write")
            yield b""
        return StreamingResponse(lost_response(), media_type="application/json")
    return data
