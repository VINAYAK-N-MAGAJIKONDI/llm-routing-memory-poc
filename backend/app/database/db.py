import os
from typing import Any, AsyncGenerator, Dict, Tuple
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.database.orm_models import Base, UserORM

DEFAULT_DEMO_USER_ID = "00000000-0000-0000-0000-000000000001"
DEFAULT_DEMO_USER_EMAIL = "demo@mindcare.local"

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _normalize_db_url(raw_url: str, local_sqlite_path: str) -> Tuple[str, Dict[str, Any]]:
    url = raw_url.strip()
    if not url:
        if os.environ.get("VERCEL") and not os.path.isabs(local_sqlite_path):
            local_sqlite_path = os.path.join("/tmp", local_sqlite_path)
        return f"sqlite+aiosqlite:///{local_sqlite_path}", {}
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql://") and "+asyncpg" not in url:
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)

    connect_args: Dict[str, Any] = {}
    if url.startswith("postgresql+asyncpg"):
        connect_args["statement_cache_size"] = 0
        parsed = urlparse(url)
        qs = parse_qs(parsed.query, keep_blank_values=True)
        sslmode = qs.pop("sslmode", [None])[0]
        qs.pop("pgbouncer", None)
        qs.pop("connection_limit", None)
        if sslmode and sslmode.lower() in ("require", "verify-ca", "verify-full"):
            connect_args["ssl"] = "require"
        clean_query = urlencode(qs, doseq=True)
        url = urlunparse(parsed._replace(query=clean_query))
    return url, connect_args


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        settings = get_settings()
        db_url, connect_args = _normalize_db_url(settings.effective_database_url, settings.local_sqlite_path)
        _engine = create_async_engine(db_url, echo=False, pool_pre_ping=True, connect_args=connect_args)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(get_engine(), expire_on_commit=False, class_=AsyncSession)
    return _session_factory


def _ensure_recommendation_event_columns(sync_conn) -> None:
    """Safely add new nullable columns to recommendation_events on existing DBs."""
    inspector = inspect(sync_conn)
    if "recommendation_events" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("recommendation_events")}
    alters = [
        ("conversation_id", "VARCHAR(64)"),
        ("message_id", "VARCHAR(64)"),
        ("trigger_reason", "TEXT"),
        ("recommendation_payload", "JSON"),
    ]
    if sync_conn.dialect.name == "postgresql":
        alters = [
            ("conversation_id", "UUID"),
            ("message_id", "UUID"),
            ("trigger_reason", "TEXT"),
            ("recommendation_payload", "JSONB"),
        ]
    for col_name, col_type in alters:
        if col_name not in existing:
            sync_conn.execute(text(f"ALTER TABLE recommendation_events ADD COLUMN {col_name} {col_type}"))


async def init_db() -> None:
    engine = get_engine()
    async with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_recommendation_event_columns)

    factory = get_session_factory()
    async with factory() as session:
        res = await session.execute(select(UserORM).where(UserORM.id == DEFAULT_DEMO_USER_ID))
        user = res.scalar_one_or_none()
        if user is None:
            session.add(
                UserORM(
                    id=DEFAULT_DEMO_USER_ID,
                    email=DEFAULT_DEMO_USER_EMAIL,
                    display_name="Demo User",
                )
            )
            await session.commit()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    factory = get_session_factory()
    async with factory() as session:
        yield session


def reset_engine() -> None:
    global _engine, _session_factory
    _engine = None
    _session_factory = None
