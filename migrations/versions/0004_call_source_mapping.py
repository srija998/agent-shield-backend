"""Call sources read any platform: paths + a learned field mapping instead of a format.

Every call source now stores where its calls are (`list_path`, `call_path`) and how its
JSON is laid out (`mapping_json`, learned from its own data and confirmed by the tester),
and is read by one generic reader (app.core.call_sources.json_api). The per-platform
`format` column is dropped.

Existing sources were all of the one old format ('maya_replay'); they are carried over
with the paths and mapping that format implied, so nobody has to reconnect.

Downgrade restores `format` as 'maya_replay' for every source (the only format the
previous code could read) and drops the new columns.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-20
"""
import json

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

# What the old 'maya_replay' reader did, expressed as a mapping. Data only — the app has
# no knowledge of any platform.
_CARRIED_OVER_MAPPING = {
    "list": {
        "items": "calls", "id": "call_id",
        "fields": {
            "started_at": "started_at", "ended_at": "ended_at", "flow": "flow_key",
            "flow_version": "flow_version", "transport": "transport", "status": "end_status",
            "disposition": "disposition", "language": "language",
        },
    },
    "call": {
        "turns": "turns", "speaker": "role", "text": "text", "order": "turn_index",
        "agent_values": ["agent"], "ignore_values": [],
        "latency": "latency_ms", "tokens": ["prompt_tokens", "completion_tokens"],
        "fields": {
            "started_at": "outcome.started_at", "ended_at": "outcome.ended_at",
            "flow": "snapshot.flow", "flow_version": "snapshot.flow_version",
            "direction": "snapshot.direction", "language": "snapshot.language",
            "transport": "snapshot.transport", "end_status": "outcome.end_status",
            "disposition": "outcome.disposition",
        },
        "collected": {"items": "values", "key": "field_key", "value": "value",
                      "status": "status", "attempts": "attempts"},
    },
}


def upgrade() -> None:
    mapping = json.dumps(_CARRIED_OVER_MAPPING).replace("'", "''")
    op.execute(
        f"""
        ALTER TABLE call_sources ADD COLUMN list_path TEXT;
        ALTER TABLE call_sources ADD COLUMN call_path TEXT;
        ALTER TABLE call_sources ADD COLUMN mapping_json TEXT;

        UPDATE call_sources
        SET list_path = '/admin/calls?limit={{limit}}',
            call_path = '/admin/calls/{{id}}',
            mapping_json = '{mapping}';

        ALTER TABLE call_sources ALTER COLUMN list_path SET NOT NULL;
        ALTER TABLE call_sources ALTER COLUMN call_path SET NOT NULL;
        ALTER TABLE call_sources ALTER COLUMN mapping_json SET NOT NULL;
        ALTER TABLE call_sources DROP COLUMN format;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE call_sources ADD COLUMN format TEXT NOT NULL DEFAULT 'maya_replay';
        ALTER TABLE call_sources ALTER COLUMN format DROP DEFAULT;
        ALTER TABLE call_sources DROP COLUMN mapping_json;
        ALTER TABLE call_sources DROP COLUMN call_path;
        ALTER TABLE call_sources DROP COLUMN list_path;
        """
    )
