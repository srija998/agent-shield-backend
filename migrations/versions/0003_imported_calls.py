"""imported_calls: one row per real recorded call, linked from each analysis of it.

Real calls were stored only inside the crash-test tables (a `scenarios` row per call with
its call id in scenarios.external_ref). Now:

  * imported_calls            one row per real call per agent — unique on (agent_id,
                              external_id), so analysing a call again REUSES its record.
                              Holds the call's own facts as queryable columns (time,
                              duration, flow + version, transport, outcome) and its
                              redacted collected fields. `imported_at` is the hook for a
                              future retention rule.
  * conversations.imported_call_id
                              each analysis of a call is still a conversation (so the Judge,
                              Explain+Fix, scoring and the report are unchanged), now linked
                              to the call it analysed: one call -> many verdicts over time.
  * scenarios.external_ref    superseded by the link above. Existing values are moved into
                              imported_calls first, then the column is dropped.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-20
"""
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE imported_calls (
            id                SERIAL PRIMARY KEY,
            agent_id          INTEGER NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
            call_source_id    INTEGER REFERENCES call_sources(id) ON DELETE SET NULL,
            source_format     TEXT,
            external_id       TEXT NOT NULL,          -- the source system's call id
            started_at        TEXT,
            ended_at          TEXT,
            duration_s        INTEGER,
            flow              TEXT,
            flow_version      TEXT,
            direction         TEXT,
            language          TEXT,
            transport         TEXT,
            end_status        TEXT,
            disposition       TEXT,
            fields_json       TEXT,                   -- collected fields, ALREADY redacted
            people_hidden     INTEGER,
            imported_at       TEXT NOT NULL,          -- first import (retention hook)
            last_imported_at  TEXT NOT NULL,
            UNIQUE (agent_id, external_id)
        );
        CREATE INDEX imported_calls_agent_started ON imported_calls (agent_id, started_at);

        ALTER TABLE conversations
            ADD COLUMN imported_call_id INTEGER REFERENCES imported_calls(id) ON DELETE SET NULL;
        CREATE INDEX conversations_imported_call ON conversations (imported_call_id);

        -- Move existing call ids out of scenarios.external_ref (one record per call).
        INSERT INTO imported_calls (agent_id, external_id, imported_at, last_imported_at)
        SELECT r.agent_id, s.external_ref, MIN(COALESCE(r.started_at, '')), MAX(COALESCE(r.started_at, ''))
        FROM scenarios s JOIN runs r ON r.id = s.run_id
        WHERE s.external_ref IS NOT NULL
        GROUP BY r.agent_id, s.external_ref;

        UPDATE conversations c
        SET imported_call_id = ic.id
        FROM scenarios s, runs r, imported_calls ic
        WHERE c.scenario_id = s.id AND s.run_id = r.id
          AND ic.agent_id = r.agent_id AND ic.external_id = s.external_ref;

        ALTER TABLE scenarios DROP COLUMN external_ref;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE scenarios ADD COLUMN external_ref TEXT;
        UPDATE scenarios s
        SET external_ref = ic.external_id
        FROM conversations c, imported_calls ic
        WHERE c.scenario_id = s.id AND c.imported_call_id = ic.id;

        DROP INDEX conversations_imported_call;
        ALTER TABLE conversations DROP COLUMN imported_call_id;
        DROP TABLE imported_calls;
        """
    )
