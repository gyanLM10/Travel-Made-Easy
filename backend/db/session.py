from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from backend.core.config import get_settings
from backend.db.models import Base

_engine = None
_SessionLocal = None


def _get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        url = settings.database_url
        connect_args = {"check_same_thread": False, "timeout": 15} if url.startswith("sqlite") else {}
        pool_kwargs = {"poolclass": NullPool} if url.startswith("sqlite") else {"pool_size": 10, "max_overflow": 20, "pool_pre_ping": True}
        _engine = create_engine(url, connect_args=connect_args, **pool_kwargs)
        if url.startswith("sqlite"):
            @event.listens_for(_engine, "connect")
            def _set_sqlite_pragma(dbapi_conn, _conn_record):
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.close()
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)
    return _engine


def reset_engine(database_url: str | None = None) -> None:
    """Reset engine (useful in tests with temporary SQLite databases)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
    if database_url is not None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        _engine = create_engine(database_url, connect_args=connect_args)
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)


def init_db() -> None:
    engine = _get_engine()
    Base.metadata.create_all(bind=engine)
    _ensure_usage_analytics_columns(engine)


def _ensure_usage_analytics_columns(engine) -> None:
    """Idempotently add token/cost columns to existing usage_analytics tables (Postgres & SQLite)."""
    inspector = inspect(engine)
    if "usage_analytics" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("usage_analytics")}
    new_cols = {
        "input_tokens": "INTEGER",
        "output_tokens": "INTEGER",
        "total_tokens": "INTEGER",
        "estimated_cost_usd": "FLOAT",
        "usage_source": "VARCHAR(16)",
    }
    missing = {name: ddl for name, ddl in new_cols.items() if name not in existing}
    if not missing:
        return
    with engine.begin() as conn:
        for col_name, col_type in missing.items():
            conn.execute(text(f"ALTER TABLE usage_analytics ADD COLUMN {col_name} {col_type}"))


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    _get_engine()
    assert _SessionLocal is not None
    db = _SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a DB session."""
    _get_engine()
    assert _SessionLocal is not None
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
