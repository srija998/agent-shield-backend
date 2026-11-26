"""Report files in object storage: AWS S3 when deployed, MinIO locally.

The only module that imports boto3. One code path for both: S3_ENDPOINT_URL points boto3
at MinIO, and boto3's own credential chain picks access keys (local) or the IAM role
(deployed) — see the "Report storage" section of app/config.py.

Keys follow `<environment>/<S3_APP_PREFIX>/reports/run-<id>.pdf` inside S3_BUCKET, where
the environment is the run's (a test of Maya's qa lands under `qa/`).
"""
import logging
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.config import S3_APP_PREFIX, S3_BUCKET, S3_ENDPOINT_URL, S3_REGION

log = logging.getLogger(__name__)


def enabled() -> bool:
    """Whether reports are saved as files at all (S3_BUCKET set)."""
    return bool(S3_BUCKET)


@lru_cache(maxsize=1)
def _client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL or None,
        region_name=S3_REGION,
        config=Config(
            retries={"mode": "standard"},
            # MinIO serves buckets by path (host/bucket/key), not as a subdomain.
            s3={"addressing_style": "path" if S3_ENDPOINT_URL else "auto"},
        ),
    )


def report_key(environment: str, run_id: int) -> str:
    return f"{environment}/{S3_APP_PREFIX}/reports/run-{run_id}.pdf"


def upload_report(environment: str, run_id: int, pdf: bytes) -> str:
    """Save one run's PDF report; returns its key. Overwrites an earlier upload of it."""
    key = report_key(environment, run_id)
    _client().put_object(
        Bucket=S3_BUCKET, Key=key, Body=pdf, ContentType="application/pdf"
    )
    return key


def download_report(key: str) -> bytes | None:
    """The saved PDF at `key`, or None when it is missing or storage cannot be read."""
    try:
        return _client().get_object(Bucket=S3_BUCKET, Key=key)["Body"].read()
    except (BotoCoreError, ClientError) as e:
        log.warning("could not read %s from bucket %s: %s", key, S3_BUCKET, e)
        return None
