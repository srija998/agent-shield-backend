"""Alembic helpers: run migrations from code, and check the DB is up to date.

The schema is owned by Alembic (`migrations/`). Apply it with `alembic upgrade head`
(run_all.sh and docker-compose do this before starting the API); the API itself only
checks, on startup, that the database is already at the latest revision.
"""
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, pool

from app.config import DATABASE_URL, DB_SCHEMA

ALEMBIC_INI = Path(__file__).resolve().parents[1] / "alembic.ini"


def sqlalchemy_url(url: str | None = None) -> str:
    """DATABASE_URL in the form SQLAlchemy needs to use the psycopg 3 driver.

    app.db connects with psycopg directly using a plain `postgresql://` URL; SQLAlchemy
    would read that as psycopg2 (not installed), so name the driver explicitly.
    """
    url = url or DATABASE_URL
    for prefix in ("postgresql+psycopg://", "postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def make_engine(url: str | None = None):
    """SQLAlchemy engine whose connections use DB_SCHEMA as their search_path."""
    return create_engine(
        sqlalchemy_url(url),
        poolclass=pool.NullPool,
        connect_args={"options": f"-c search_path={DB_SCHEMA}"},
    )


def alembic_config(url: str | None = None) -> Config:
    cfg = Config(str(ALEMBIC_INI))
    if url:
        cfg.attributes["database_url"] = sqlalchemy_url(url)
    return cfg


def upgrade_to_head(url: str | None = None) -> None:
    """Same as `alembic upgrade head`."""
    command.upgrade(alembic_config(url), "head")


def head_revision() -> str | None:
    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def current_revision(url: str | None = None) -> str | None:
    engine = make_engine(url)
    try:
        with engine.connect() as conn:
            return MigrationContext.configure(
                conn, opts={"version_table_schema": DB_SCHEMA}
            ).get_current_revision()
    finally:
        engine.dispose()


def ensure_schema_current(url: str | None = None) -> None:
    """Fail fast, with the fix in the message, if migrations haven't been applied."""
    current, head = current_revision(url), head_revision()
    if current != head:
        raise RuntimeError(
            f"Database schema is at revision {current or 'none'}, but the code expects "
            f"{head}. Run `alembic upgrade head` (from the repo root, with the venv "
            f"active) and start the backend again."
        )
