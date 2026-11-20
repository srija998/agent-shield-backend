"""Real-call analysis: call sources, imported runs, and each scenario's source call.

  * call_sources            one saved connection per agent to wherever that agent's
                            recorded calls live (format + base URL + token), set up in the UI.
  * runs.source             'test' (a crash-test run, every existing row) or 'imported'
                            (recorded calls pulled from a call source and analysed).
  * scenarios.external_ref  the source system's id for the call a scenario was built from.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-20
"""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE call_sources (
            id          SERIAL PRIMARY KEY,
            agent_id    INTEGER NOT NULL UNIQUE REFERENCES agents(id) ON DELETE CASCADE,
            name        TEXT NOT NULL,
            format      TEXT NOT NULL,        -- which reader parses it, e.g. maya_replay
            base_url    TEXT NOT NULL,
            token       TEXT,                 -- sent as a Bearer token; never returned by the API
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        );

        ALTER TABLE runs ADD COLUMN source TEXT NOT NULL DEFAULT 'test';
        ALTER TABLE scenarios ADD COLUMN external_ref TEXT;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE scenarios DROP COLUMN external_ref;
        ALTER TABLE runs DROP COLUMN source;
        DROP TABLE call_sources;
        """
    )
