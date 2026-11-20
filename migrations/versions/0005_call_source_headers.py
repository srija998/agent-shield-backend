"""Extra request headers on call sources (e.g. X-Tenant, X-API-Key).

Some call-log APIs need more than a Bearer token — a tenant / client header, an API-key
header, a cookie. They are stored per source as a JSON object of header name -> value and
sent with every request to that source. Existing sources get none.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-20
"""
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE call_sources ADD COLUMN headers_json TEXT NOT NULL DEFAULT '{}'")


def downgrade() -> None:
    op.execute("ALTER TABLE call_sources DROP COLUMN headers_json")
