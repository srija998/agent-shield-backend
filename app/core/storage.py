"""Report files in object storage: AWS S3 when deployed, MinIO locally.

The only module that imports boto3. One code path for both: S3_ENDPOINT_URL points boto3
at MinIO, and boto3's own credential chain picks access keys (local) or the IAM role
(deployed) — see the "Report storage" section of app/config.py.

Every tenant has its own bucket (S3_BUCKET_PATTERN, e.g. `{tenant}-imports-nonprod`), and
inside it each application has a folder per environment:

    <tenant bucket>/<environment>/<S3_APP_PREFIX>/reports/run-<id>.pdf
    venice-imports-nonprod/qa/agent-shield/reports/run-42.pdf

The environment is the run's (a test of Maya's qa lands under `qa/`). A saved report is
remembered as its location, `<bucket>/<key>`, so reading it back needs no tenant lookup.
"""
import logging
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.config import S3_APP_PREFIX, S3_BUCKET_PATTERN, S3_ENDPOINT_URL, S3_REGION

log = logging.getLogger(__name__)


def enabled() -> bool:
    """Whether reports are saved as files at all (S3_BUCKET_PATTERN set)."""
    return bool(S3_BUCKET_PATTERN)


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


def tenant_bucket(tenant: str) -> str:
    """The tenant's bucket. Bucket names allow no underscores or capitals, so
    `client_a` becomes `client-a`."""
    return S3_BUCKET_PATTERN.format(tenant=tenant.strip().lower().replace("_", "-"))


def report_key(environment: str, run_id: int) -> str:
    return f"{environment}/{S3_APP_PREFIX}/reports/run-{run_id}.pdf"


def upload_report(tenant: str, environment: str, run_id: int, pdf: bytes) -> str:
    """Save one run's PDF report in its tenant's bucket; returns its location
    `<bucket>/<key>`. Overwrites an earlier upload of it."""
    bucket, key = tenant_bucket(tenant), report_key(environment, run_id)
    obj = {"Bucket": bucket, "Key": key, "Body": pdf, "ContentType": "application/pdf"}
    try:
        _client().put_object(**obj)
    except ClientError as e:
        # Local MinIO only: a new tenant's bucket is created on first use. In AWS the
        # buckets belong to the platform, so a missing one stays an error.
        if not S3_ENDPOINT_URL or e.response.get("Error", {}).get("Code") != "NoSuchBucket":
            raise
        _client().create_bucket(Bucket=bucket)
        _client().put_object(**obj)
    return f"{bucket}/{key}"


def download_report(location: str) -> bytes | None:
    """The saved PDF at `<bucket>/<key>`, or None when it is missing or storage cannot be
    read."""
    bucket, _, key = location.partition("/")
    try:
        return _client().get_object(Bucket=bucket, Key=key)["Body"].read()
    except (BotoCoreError, ClientError) as e:
        log.warning("could not read report %s: %s", location, e)
        return None
