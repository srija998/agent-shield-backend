"""Where each run's PDF report is saved in object storage (S3, MinIO locally).

runs.report_pdf_key is the saved file's location, `<tenant bucket>/<key>`, e.g.
`venice-imports-nonprod/qa/agent-shield/reports/run-42.pdf`. NULL = no PDF saved
(storage not configured, the upload failed, or the run is older than this feature).

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-26
"""
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE runs ADD COLUMN report_pdf_key TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE runs DROP COLUMN report_pdf_key")
