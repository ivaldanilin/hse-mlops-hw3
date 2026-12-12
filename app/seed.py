import asyncio
import json
import os
import secrets

from . import db
from .retrieval import index_documents
from .settings import ROOT


async def seed(namespace="main", tokens=None):
    state = json.loads((ROOT / "data/service_state.json").read_text())
    tokens = tokens or {row["user_id"]: secrets.token_urlsafe(32) for row in state["identities"]}
    async with db.pool.connection() as conn:
        for identity in state["identities"]:
            await conn.execute("INSERT INTO app.identities VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                               (namespace, identity["user_id"], identity["tenant_id"], identity["role"]))
            await conn.execute("INSERT INTO app.tokens VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                               (db.digest(tokens[identity["user_id"]]), namespace, identity["user_id"]))
        for account in state["accounts"]:
            await conn.execute("INSERT INTO domain.accounts VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                               (namespace, account["tenant_id"], db.Jsonb(account)))
        for status in state["service_statuses"]:
            await conn.execute("INSERT INTO domain.statuses VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                               (namespace, status["service_id"], status["region"], db.Jsonb(status)))
        for ticket in state["tickets"]:
            await conn.execute("""
                INSERT INTO domain.tickets (namespace,ticket_id,user_id,tenant_id,data)
                VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING
            """, (namespace, ticket["ticket_id"], ticket["user_id"], ticket["tenant_id"], db.Jsonb(ticket)))
        for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines():
            doc = json.loads(line)
            await conn.execute("""INSERT INTO app.documents VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                                  ON CONFLICT DO NOTHING""", (namespace, doc["document_id"], doc["version"], doc["title"],
                                  doc["text"], doc["scope"], doc["tenant_id"], doc["status"], doc["source_kind"]))
    await index_documents(namespace)
    return tokens


async def main():
    async with db.lifespan(None):
        tokens = {user: os.environ[user.upper() + "_TOKEN"] for user in ("alice", "anton", "olga", "boris")}
        await seed(tokens=tokens)
        counts = await db.one("""SELECT (SELECT count(*) FROM app.chunks WHERE namespace='main') AS chunks,
                                        (SELECT count(*) FROM domain.tickets WHERE namespace='main') AS tickets""")
        print(json.dumps(counts))


if __name__ == "__main__":
    asyncio.run(main())
