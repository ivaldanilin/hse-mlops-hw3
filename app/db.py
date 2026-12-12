import hashlib
import json
from contextlib import asynccontextmanager

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

pool = AsyncConnectionPool("", open=False, min_size=1, max_size=16, kwargs={"row_factory": dict_row})


@asynccontextmanager
async def lifespan(app):
    await pool.open()
    await pool.wait()
    yield
    await pool.close()


async def query(statement, params=()):
    async with pool.connection() as conn:
        cursor = await conn.execute(statement, params)
        return await cursor.fetchall() if cursor.description else []


async def one(statement, params=()):
    rows = await query(statement, params)
    return rows[0] if rows else None


def digest(value):
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


async def consume_fault(namespace, kind):
    return await one("""
        UPDATE app.faults SET remaining = remaining - 1
        WHERE namespace = %s AND kind = %s AND remaining > 0 RETURNING kind
    """, (namespace, kind)) is not None
