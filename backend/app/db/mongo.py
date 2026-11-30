"""Motor (async) MongoDB client + index bootstrap."""
from __future__ import annotations

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from backend.app.config import get_settings


_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


def get_mongo_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncIOMotorClient(
            settings.mongo_url,
            maxPoolSize=50,
            minPoolSize=5,
            serverSelectionTimeoutMS=5000,
        )
    return _client


def get_mongo_db() -> AsyncIOMotorDatabase:
    global _db
    if _db is None:
        settings = get_settings()
        _db = get_mongo_client()[settings.mongo_db]
    return _db


async def ensure_mongo_indexes() -> None:
    """Create indexes idempotently. Called once at app startup."""
    db = get_mongo_db()

    # clickstream_events — time-series lookups per customer
    cs = db["clickstream_events"]
    await cs.create_index([("customer_id", 1), ("timestamp", -1)])
    await cs.create_index([("event_type", 1)])
    await cs.create_index([("timestamp", -1)])

    # support_tickets — multi-turn transcripts
    tk = db["support_tickets"]
    await tk.create_index([("customer_id", 1), ("created_at", -1)])
    await tk.create_index([("priority", 1)])
    await tk.create_index([("status", 1)])
    await tk.create_index([("escalated", 1)])

    # agent_eval_traces — prompt eval audit log
    tr = db["agent_eval_traces"]
    await tr.create_index([("trace_id", 1)], unique=True)
    await tr.create_index([("customer_id", 1)])
    await tr.create_index([("prompt_version", 1), ("created_at", -1)])
    await tr.create_index([("schema_valid", 1)])
    await tr.create_index([("guardrail_passed", 1)])


async def check_mongo_health() -> dict:
    try:
        db = get_mongo_db()
        await db.command("ping")
        return {"mongo": "ok"}
    except Exception as e:  # pragma: no cover
        return {"mongo": "degraded", "error": str(e)}


async def close_mongo() -> None:
    global _client, _db
    if _client is not None:
        _client.close()
        _client = None
    _db = None
