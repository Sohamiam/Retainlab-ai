"""Async + sync SQLAlchemy engine factories for PostgreSQL + pgvector."""
from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    create_async_engine,
)
from sqlalchemy.orm import Session, sessionmaker

from backend.app.config import get_settings


_async_engine: AsyncEngine | None = None
_sync_engine = None
_AsyncSessionLocal = None
_SyncSessionLocal = None


def get_async_engine() -> AsyncEngine:
    global _async_engine
    if _async_engine is None:
        settings = get_settings()
        _async_engine = create_async_engine(
            settings.database_url,
            pool_size=20,
            max_overflow=10,
            pool_pre_ping=True,
            echo=False,
        )
    return _async_engine


def get_sync_engine():
    global _sync_engine
    if _sync_engine is None:
        settings = get_settings()
        _sync_engine = create_engine(
            settings.database_url_sync,
            pool_size=10,
            max_overflow=5,
            pool_pre_ping=True,
            echo=False,
        )
    return _sync_engine


def get_async_session_factory() -> sessionmaker:
    global _AsyncSessionLocal
    if _AsyncSessionLocal is None:
        _AsyncSessionLocal = sessionmaker(
            bind=get_async_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )
    return _AsyncSessionLocal


def get_sync_session_factory() -> sessionmaker:
    global _SyncSessionLocal
    if _SyncSessionLocal is None:
        _SyncSessionLocal = sessionmaker(
            bind=get_sync_engine(),
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )
    return _SyncSessionLocal


@asynccontextmanager
async def get_async_session() -> AsyncIterator[AsyncSession]:
    factory = get_async_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@contextmanager
def get_sync_session() -> Iterator[Session]:
    factory = get_sync_session_factory()
    with factory() as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


async def check_postgres_health() -> dict:
    """Lightweight health probe used by /health."""
    async with get_async_session() as sess:
        r = await sess.execute(text("SELECT 1 AS ok"))
        row = r.scalar()
        return {"postgres": "ok" if row == 1 else "degraded"}


async def ensure_vector_extension() -> None:
    """Idempotent — docker-compose already runs schemas.sql, but this is defensive."""
    async with get_async_session() as sess:
        await sess.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


async def close_postgres() -> None:
    global _async_engine, _sync_engine, _AsyncSessionLocal, _SyncSessionLocal
    if _async_engine is not None:
        await _async_engine.dispose()
        _async_engine = None
    if _sync_engine is not None:
        _sync_engine.dispose()
        _sync_engine = None
    _AsyncSessionLocal = None
    _SyncSessionLocal = None
