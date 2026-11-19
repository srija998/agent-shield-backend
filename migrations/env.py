"""Alembic environment for AgentShield.

The app itself talks to PostgreSQL with raw SQL through psycopg (app/db.py) — there are no
ORM models, so `target_metadata` is None and `alembic revision --autogenerate` has nothing
to compare against. Write each migration's SQL by hand with `op.execute(...)` (or
`op.add_column(...)` etc.).

SQLAlchemy is used here only as Alembic's connection layer, via the psycopg 3 driver the
app already depends on.
"""
from logging.config import fileConfig

from alembic import context
from sqlalchemy.schema import CreateSchema

from app.config import DB_SCHEMA
from app.db_migrations import make_engine, sqlalchemy_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# No ORM models — see the module docstring.
target_metadata = None


def _url() -> str:
    # A caller (app.db_migrations, tests) may pass an explicit URL; otherwise use
    # DATABASE_URL from .env.
    return config.attributes.get("database_url") or sqlalchemy_url()


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    context.configure(
        url=_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        version_table_schema=DB_SCHEMA,
    )
    with context.begin_transaction():
        if DB_SCHEMA != "public":
            context.execute(f"CREATE SCHEMA IF NOT EXISTS {DB_SCHEMA}")
        context.execute(f"SET search_path TO {DB_SCHEMA}")
        context.run_migrations()


def run_migrations_online() -> None:
    # Every connection uses DB_SCHEMA as its search_path, so the migrations' unqualified
    # table names land in that schema; alembic_version is kept there too.
    connectable = make_engine(_url())
    with connectable.connect() as connection:
        if DB_SCHEMA != "public":
            connection.execute(CreateSchema(DB_SCHEMA, if_not_exists=True))
            connection.commit()
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            version_table_schema=DB_SCHEMA,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
