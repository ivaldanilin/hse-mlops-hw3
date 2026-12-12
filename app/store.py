import uuid

from fastapi import HTTPException
from psycopg.errors import UniqueViolation

from . import db
from .contracts import ProposalOutput


async def conversation(user, conversation_id):
    row = await db.one("SELECT * FROM app.conversations WHERE id=%s AND namespace=%s AND user_id=%s",
                       (conversation_id, user.namespace, user.user_id))
    if row is None:
        raise HTTPException(404, "Conversation not found")
    return row


async def begin_request(user, body, config):
    await conversation(user, body.conversation_id)
    body_hash = db.digest({"conversation_id": str(body.conversation_id), "text": body.text})
    try:
        async with db.pool.connection() as conn:
            cursor = await conn.execute("""
                INSERT INTO app.requests (id,namespace,user_id,conversation_id,idempotency_key,body_hash,text,status,config)
                VALUES (%s,%s,%s,%s,%s,%s,%s,'running',%s)
                ON CONFLICT (namespace,user_id,idempotency_key) DO NOTHING RETURNING *
            """, (uuid.uuid4(), user.namespace, user.user_id, body.conversation_id, body.idempotency_key,
                  body_hash, body.text, db.Jsonb(config)))
            row = await cursor.fetchone()
            if row:
                await conn.execute("UPDATE app.proposals SET status='superseded' WHERE conversation_id=%s AND status='pending'",
                                   (body.conversation_id,))
                return row, False
            cursor = await conn.execute("SELECT * FROM app.requests WHERE namespace=%s AND user_id=%s AND idempotency_key=%s",
                                        (user.namespace, user.user_id, body.idempotency_key))
            row = await cursor.fetchone()
            if row["body_hash"] != body_hash:
                raise HTTPException(409, "Idempotency key reused with different content")
            if row["status"] != "completed":
                raise HTTPException(409, {"request_id": str(row["id"]), "status": row["status"]})
            return row, True
    except UniqueViolation:
        raise HTTPException(409, "A request is already running in this conversation") from None


async def history(conversation_id, limit):
    rows = await db.query("SELECT role,content FROM app.messages WHERE conversation_id=%s ORDER BY id DESC LIMIT %s",
                          (conversation_id, limit))
    return list(reversed(rows))


async def finish_request(row, status, answer, recorder):
    async with db.pool.connection() as conn:
        await conn.execute("""
            UPDATE app.requests SET status=%s,answer=%s,metrics=%s,events=%s,ended_at=now() WHERE id=%s
        """, (status, answer, db.Jsonb(recorder.finish(status)), db.Jsonb(recorder.events), row["id"]))
        if status == "completed":
            for role, text in (("user", row["text"]), ("assistant", answer)):
                await conn.execute("INSERT INTO app.messages (conversation_id,request_id,role,content) VALUES (%s,%s,%s,%s)",
                                   (row["conversation_id"], row["id"], role, text))
        else:
            await conn.execute("UPDATE app.proposals SET status='superseded' WHERE request_id=%s AND status='pending'", (row["id"],))


async def propose(user, row, payload):
    proposal_id = uuid.uuid4()
    payload_hash = db.digest(payload)
    async with db.pool.connection() as conn:
        await conn.execute("UPDATE app.proposals SET status='superseded' WHERE conversation_id=%s AND status='pending'",
                           (row["conversation_id"],))
        await conn.execute("""
            INSERT INTO app.proposals (id,namespace,user_id,conversation_id,request_id,payload,payload_hash,status)
            VALUES (%s,%s,%s,%s,%s,%s,%s,'pending')
        """, (proposal_id, user.namespace, user.user_id, row["conversation_id"], row["id"], db.Jsonb(payload), payload_hash))
    return ProposalOutput(proposal_id=proposal_id, payload_hash=payload_hash, payload=payload,
                          status="pending", confirmation_required=True).model_dump(mode="json")
