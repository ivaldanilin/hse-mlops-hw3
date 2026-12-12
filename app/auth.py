import hmac
import os
from dataclasses import dataclass, field

from fastapi import Header, HTTPException

from . import db


@dataclass
class Identity:
    namespace: str
    user_id: str
    tenant_id: str
    role: str
    token: str = field(repr=False)


async def authenticate(authorization: str = Header(default="")):
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "Bearer token required")
    token = authorization[7:]
    identity = await db.one("""
        SELECT i.* FROM app.tokens t JOIN app.identities i USING (namespace, user_id)
        WHERE t.token_hash = %s
    """, (db.digest(token),))
    if identity is None:
        raise HTTPException(401, "Invalid token")
    return Identity(**identity, token=token)


def admin(authorization: str = Header(default="")):
    expected = os.environ.get("ADMIN_TOKEN", "")
    if not expected or not hmac.compare_digest(authorization, "Bearer " + expected):
        raise HTTPException(403, "Administrator token required")
