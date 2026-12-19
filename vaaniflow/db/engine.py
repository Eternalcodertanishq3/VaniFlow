"""
SQLAlchemy 2.0 async engine manager with SQLite WAL PRAGMAs and PostgreSQL support.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from vaaniflow.config import Settings, resolve_database_url
from vaaniflow.db.models import Base


def is_sqlite_url(database_url: str) -> bool:
    """Return True if database_url targets SQLite."""
    return database_url.strip().lower().startswith("sqlite")


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    try:
        parsed = make_url(database_url)
    except Exception:
        return
    if parsed.database and parsed.database != ":memory:":
        Path(parsed.database).resolve().parent.mkdir(parents=True, exist_ok=True)


def _apply_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
    cursor = dbapi_conn.cursor()
    try:
        # Set busy_timeout FIRST so journal_mode=WAL waits instead of failing immediately
        # when multiple processes open a fresh SQLite DB concurrently.
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


class DatabaseManager:
    """Manages async SQLAlchemy engine, sessionmaker, schema init, and clean disposal."""

    def __init__(self, database_url: str | None = None, *, app_settings: Settings | None = None) -> None:
        self.database_url = database_url or resolve_database_url(app_settings)
        self.is_sqlite = is_sqlite_url(self.database_url)
        if self.is_sqlite:
            _ensure_sqlite_parent_dir(self.database_url)

        engine_kwargs: dict[str, Any] = {
            "future": True,
            "pool_pre_ping": not self.is_sqlite,
        }
        if self.is_sqlite:
            engine_kwargs["connect_args"] = {"timeout": 5.0}

        self.engine: AsyncEngine = create_async_engine(self.database_url, **engine_kwargs)
        if self.is_sqlite:
            event.listen(self.engine.sync_engine, "connect", _apply_sqlite_pragmas)

        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def init_schema(self) -> None:
        """Create schema tables if missing (idempotent)."""
        async with self._init_lock:
            async with self.engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            self._initialized = True

    async def ensure_initialized(self) -> None:
        """Lazily initialize schema on first use."""
        if not self._initialized:
            await self.init_schema()

    def session(self) -> AsyncSession:
        """Create a new AsyncSession."""
        return self.session_factory()

    async def ping(self) -> bool:
        """Run lightweight SELECT 1 connectivity check."""
        try:
            await self.ensure_initialized()
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def get_sqlite_pragmas(self) -> dict[str, Any]:
        """Inspect active SQLite PRAGMAs (for readiness diagnostics & tests)."""
        if not self.is_sqlite:
            return {}
        async with self.engine.connect() as conn:
            jm = (await conn.execute(text("PRAGMA journal_mode"))).scalar()
            sync = (await conn.execute(text("PRAGMA synchronous"))).scalar()
            fk = (await conn.execute(text("PRAGMA foreign_keys"))).scalar()
            bt = (await conn.execute(text("PRAGMA busy_timeout"))).scalar()
            return {
                "journal_mode": str(jm).lower() if jm is not None else "",
                "synchronous": sync,
                "foreign_keys": fk,
                "busy_timeout": bt,
            }

    async def close(self) -> None:
        """Dispose database engine connections cleanly."""
        await self.engine.dispose()
