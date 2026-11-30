"""Uploaded test suites that are played word for word.

`verbatim` on test_cases (the stored library) and scenarios (each run's frozen copy).
TRUE = a case the user uploaded: the runner sends its seed_turns exactly as written, in
order, every one of them, and nothing else — no AI Caller, no adaptive follow-up, no
MAX_TESTER_TURNS cut. FALSE (every existing row) = unchanged behaviour.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-30
"""
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE test_cases ADD COLUMN verbatim BOOLEAN NOT NULL DEFAULT FALSE")
    op.execute("ALTER TABLE scenarios ADD COLUMN verbatim BOOLEAN NOT NULL DEFAULT FALSE")


def downgrade() -> None:
    op.execute("ALTER TABLE scenarios DROP COLUMN verbatim")
    op.execute("ALTER TABLE test_cases DROP COLUMN verbatim")
