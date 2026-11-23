"""A request id on run groups, so a retried Temporal setup step cannot duplicate a batch.

AgentShieldTestWorkflow creates its run rows inside an activity (create_test_batch), and
Temporal retries an activity that fails part-way. Each batch it creates is tagged with the
Temporal workflow run id that asked for it; a retry finds the batch already there and
reuses it instead of inserting a second one. Batches started from the HTTP API have no
request id (NULL), and a UNIQUE column allows any number of NULLs.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-23
"""
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE run_groups ADD COLUMN request_id TEXT UNIQUE")


def downgrade() -> None:
    op.execute("ALTER TABLE run_groups DROP COLUMN request_id")
