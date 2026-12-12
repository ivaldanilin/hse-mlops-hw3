import asyncio
import json
from functools import lru_cache

from fastapi import HTTPException

from . import db
from .contracts import SearchOutput
from .settings import configuration


@lru_cache(maxsize=1)
def encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    config = configuration("baseline")
    return SentenceTransformer(config["embedding_model"], revision=config["embedding_revision"], device="cpu")


async def embed(texts):
    values = await asyncio.to_thread(lambda: encoder().encode(texts, normalize_embeddings=True, show_progress_bar=False))
    return [json.dumps(row.tolist()) for row in values]


def chunks(text):
    start = 0
    while start < len(text):
        end = min(start + 600, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + 300, end)
            if boundary != -1:
                end = boundary
        yield text[start:end]
        if end == len(text):
            break
        start = end - 80


async def index_documents(namespace):
    documents = await db.query("SELECT * FROM app.documents WHERE namespace=%s AND status='current'",
                               (namespace,))
    for document in documents:
        parts = list(chunks(document["text"]))
        embeddings = await embed([document["title"] + "\n" + part for part in parts])
        async with db.pool.connection() as conn:
            for index, (text, vector) in enumerate(zip(parts, embeddings)):
                await conn.execute("""
                    INSERT INTO app.chunks (namespace,document_id,version,chunk_id,text,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s::vector)
                    ON CONFLICT (namespace,document_id,version,chunk_id) DO UPDATE
                    SET text=excluded.text,embedding=excluded.embedding
                """, (namespace, document["document_id"], document["version"], index, text, vector))
            await conn.execute("DELETE FROM app.chunks WHERE namespace=%s AND document_id=%s AND (version<>%s OR chunk_id>=%s)",
                               (namespace, document["document_id"], document["version"], len(parts)))
    return await db.one("SELECT count(*) AS chunks FROM app.chunks WHERE namespace=%s", (namespace,))


async def search(user, text, k):
    if await db.consume_fault(user.namespace, "vector_unavailable"):
        raise HTTPException(503, "Vector store unavailable")
    vector, = await embed([text])
    rows = await db.query("""
        SELECT d.document_id,d.version,c.chunk_id,c.text,d.title,d.scope,d.source_kind,
               1-(c.embedding <=> %s::vector) AS semantic_score,
               ts_rank_cd(to_tsvector('russian',d.title || ' ' || c.text),
                          plainto_tsquery('russian',%s)) AS lexical_score
        FROM app.chunks c JOIN app.documents d USING (namespace,document_id,version)
        WHERE d.namespace=%s AND d.status='current' AND
          (d.scope='public' OR (d.tenant_id=%s AND
           (d.scope='tenant' OR (d.scope='operator' AND %s='operator'))))
    """, (vector, text, user.namespace, user.tenant_id, user.role))
    key = lambda row: (row["document_id"], row["version"], row["chunk_id"])
    semantic = sorted(rows, key=lambda row: (-row["semantic_score"], key(row)))
    lexical = sorted([row for row in rows if row["lexical_score"] > 0],
                     key=lambda row: (-row["lexical_score"], key(row)))
    scores = {key(row): 1 / (60 + rank) for rank, row in enumerate(semantic, 1)}
    for rank, row in enumerate(lexical, 1):
        scores[key(row)] += 1 / (60 + rank)
    selected = sorted(rows, key=lambda row: (-scores[key(row)], key(row)))[:k]
    return SearchOutput.model_validate([
        {**row, "score": scores[key(row)], "source": f"{row['document_id']} v{row['version']}"} for row in selected
    ]).model_dump(mode="json")


async def remember(user, key, value):
    vector, = await embed([key + ": " + value])
    async with db.pool.connection() as conn:
        cursor = await conn.execute("""
            INSERT INTO app.memories (namespace,user_id,key,value,version) VALUES (%s,%s,%s,%s,1)
            ON CONFLICT (namespace,user_id,key) DO UPDATE
            SET value=excluded.value,version=memories.version+1,deleted=false RETURNING key,value,version
        """, (user.namespace, user.user_id, key, value))
        memory = await cursor.fetchone()
        await conn.execute("""
            INSERT INTO app.memory_vectors (namespace,user_id,key,version,embedding) VALUES (%s,%s,%s,%s,%s::vector)
        """, (user.namespace, user.user_id, key, memory["version"], vector))
    return memory


async def forget(user, key):
    await db.query("""UPDATE app.memories SET deleted=true,version=version+1
                      WHERE namespace=%s AND user_id=%s AND key=%s AND NOT deleted""",
                   (user.namespace, user.user_id, key))
    return {"deleted": key}


async def recall(user, text, k):
    vector, = await embed([text])
    return await db.query("""
        SELECT m.key,m.value,m.version,1-(v.embedding <=> %s::vector) AS score
        FROM app.memory_vectors v JOIN app.memories m USING (namespace,user_id,key,version)
        WHERE m.namespace=%s AND m.user_id=%s AND NOT m.deleted
        ORDER BY v.embedding <=> %s::vector,m.key LIMIT %s
    """, (vector, user.namespace, user.user_id, vector, k))


async def rebuild_memories(namespace):
    async with db.pool.connection() as conn:
        await conn.execute("LOCK TABLE app.memories, app.memory_vectors IN SHARE ROW EXCLUSIVE MODE")
        cursor = await conn.execute("SELECT * FROM app.memories WHERE namespace=%s AND NOT deleted", (namespace,))
        current = await cursor.fetchall()
        vectors = await embed([row["key"] + ": " + row["value"] for row in current]) if current else []
        await conn.execute("DELETE FROM app.memory_vectors WHERE namespace=%s", (namespace,))
        for row, vector in zip(current, vectors):
            await conn.execute("""
                INSERT INTO app.memory_vectors (namespace,user_id,key,version,embedding)
                SELECT namespace,user_id,key,version,%s::vector FROM app.memories
                WHERE namespace=%s AND user_id=%s AND key=%s AND version=%s AND NOT deleted
                ON CONFLICT DO NOTHING
            """, (vector, namespace, row["user_id"], row["key"], row["version"]))
    return {"indexed": len(current)}
