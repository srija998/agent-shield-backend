"""Central config: load environment once, expose as simple module-level constants.

Every setting comes from an environment variable (in Kubernetes: a ConfigMap or Secret).
The defaults are for running locally with run_all.sh; nothing here needs a code change to
run somewhere else. `.env.example` documents every variable.
"""
import logging
import os
import re

import yaml
from dotenv import load_dotenv

# Load .env from the working directory if there is one (local dev). Real environment
# variables always win — load_dotenv never overrides them — and in a container there is
# simply no .env file.
load_dotenv()

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def env_list(name: str, default: str = "") -> list[str]:
    """Comma-separated env var -> list of non-empty, trimmed items."""
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
# The model the Judge grades conversations with. Empty = LLM_MODEL. Worth setting to a
# stronger model than LLM_MODEL: the Judge is a measurement, and a small model is the
# least consistent part of a run (app/core/judge.py).
JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "") or LLM_MODEL
SAMPLE_BOT_URL: str = os.getenv("SAMPLE_BOT_URL", "http://localhost:8001/chat")
# LLM-backed RAG agent (real, non-deterministic test target) on :8002.
SAMPLE_RAG_BOT_URL: str = os.getenv("SAMPLE_RAG_BOT_URL", "http://localhost:8002/chat")

# PostgreSQL connection string. Override in .env to point at another host/db.
DATABASE_URL: str = os.getenv(
    "DATABASE_URL", "postgresql://localhost:5432/agentshield"
)
# PostgreSQL schema the app's tables live in. "public" (the default) needs nothing set up;
# any other name is created by the migrations if missing, and every connection — the app's
# and Alembic's — uses it via search_path.
DB_SCHEMA: str = os.getenv("DB_SCHEMA", "public")
if not re.fullmatch(r"[a-z_][a-z0-9_]*", DB_SCHEMA):
    raise ValueError(f"DB_SCHEMA must be a lowercase SQL identifier, got {DB_SCHEMA!r}")

# --- HTTP API ----------------------------------------------------------------
# Browser origins allowed to call the API (CORS), comma-separated — the frontend's URL(s),
# e.g. "https://agentshield.example.com". "*" allows any origin (local experiments only).
CORS_ALLOWED_ORIGINS: list[str] = env_list(
    "CORS_ALLOWED_ORIGINS", "http://localhost:3100,http://127.0.0.1:3100"
)

# API token auth (app/auth.py). Set either or both; in production from a Secret.
# Both empty (the local default) = auth OFF.
#   API_TOKENS        — the tokens themselves, comma-separated (e.g. from
#                       `openssl rand -base64 32`; at least 16 characters each).
#   API_TOKEN_HASHES  — "name:sha256hex" entries from `python scripts/create_api_token.py
#                       <name>`, if you'd rather not store the tokens themselves.
API_TOKENS: list[str] = env_list("API_TOKENS", "")
API_TOKEN_HASHES: list[str] = env_list("API_TOKEN_HASHES", "")

# --- Logging -----------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
# "text" (readable, default) or "json" (one JSON object per line, for log collectors).
LOG_FORMAT: str = os.getenv("LOG_FORMAT", "text").lower()

# --- Environments of the agents under test -------------------------------------
# An agent under test (e.g. Maya) can be deployed as dev, qa, uat... Each environment has
# its own connection, knowledge, test cases, flows, call source and runs, all in this one
# database. The UI sends the chosen one as the X-AgentShield-Env header; a request without
# it uses DEFAULT_ENVIRONMENT. Names are lowercase identifiers.
ENVIRONMENTS: list[str] = env_list("ENVIRONMENTS", "dev,qa,uat")
DEFAULT_ENVIRONMENT: str = os.getenv("DEFAULT_ENVIRONMENT", "dev").strip()
for _env_name in ENVIRONMENTS:
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", _env_name):
        raise ValueError(f"ENVIRONMENTS entries must be lowercase names, got {_env_name!r}")
if DEFAULT_ENVIRONMENT not in ENVIRONMENTS:
    raise ValueError(
        f"DEFAULT_ENVIRONMENT {DEFAULT_ENVIRONMENT!r} is not in ENVIRONMENTS {ENVIRONMENTS}"
    )

# --- Startup seeding ---------------------------------------------------------
# On API startup, create the sample agents + demo customers from mapping.yaml /
# inventory.yaml if they don't exist. Handy locally and for demos; set to false in an
# environment where the sample agents aren't deployed.
SEED_SAMPLE_DATA: bool = env_bool("SEED_SAMPLE_DATA", True)

# Demo safety: cap scenarios per run so a live run finishes well under ~90s.
MAX_SCENARIOS: int = int(os.getenv("MAX_SCENARIOS", "10"))

# --- Temporal ----------------------------------------------------------------
# Where the Temporal server is. `temporal server start-dev` listens on 7233 by default
# and serves its Web UI on 8233. Nothing in the app requires Temporal yet — these only
# take effect for the worker and for code that explicitly asks for a client.
TEMPORAL_ADDRESS: str = os.getenv("TEMPORAL_ADDRESS", "localhost:7233")
TEMPORAL_NAMESPACE: str = os.getenv("TEMPORAL_NAMESPACE", "default")
# The queue a worker polls and a client targets. One queue for now; splitting it later
# (e.g. cheap DB work vs. expensive LLM work) is a worker-config change, not a code one.
TEMPORAL_TASK_QUEUE: str = os.getenv("TEMPORAL_TASK_QUEUE", "agentshield")
# Securing the connection (all optional; leave unset for a local dev server):
#   TEMPORAL_API_KEY          — Temporal Cloud API-key auth (implies TLS)
#   TEMPORAL_TLS=true         — TLS using the system CA bundle
#   TEMPORAL_TLS_CERT_PATH /  — mTLS client certificate + key (implies TLS), e.g. files
#   TEMPORAL_TLS_KEY_PATH       mounted from a Kubernetes Secret
#   TEMPORAL_TLS_CA_PATH      — custom CA for the server certificate
#   TEMPORAL_TLS_SERVER_NAME  — override the expected server name (SNI)
TEMPORAL_API_KEY: str = os.getenv("TEMPORAL_API_KEY", "")
TEMPORAL_TLS: bool = env_bool("TEMPORAL_TLS", False)
TEMPORAL_TLS_CERT_PATH: str = os.getenv("TEMPORAL_TLS_CERT_PATH", "")
TEMPORAL_TLS_KEY_PATH: str = os.getenv("TEMPORAL_TLS_KEY_PATH", "")
TEMPORAL_TLS_CA_PATH: str = os.getenv("TEMPORAL_TLS_CA_PATH", "")
TEMPORAL_TLS_SERVER_NAME: str = os.getenv("TEMPORAL_TLS_SERVER_NAME", "")
# Workflows started through Temporal carry a signed proof of the caller's API token
# (app.temporal.auth). The proof names the time it was made; the worker refuses it when
# that time is more than this many seconds away from when Temporal started the workflow.
# Allows for clock difference between the caller and the Temporal server.
TEMPORAL_AUTH_MAX_SKEW_S: float = env_float("TEMPORAL_AUTH_MAX_SKEW_S", 300.0)

# --- Concurrency -------------------------------------------------------------
# How many agents one batch crash-tests at the same time. Under Temporal this is passed
# into RunGroupWorkflow and enforced there, so it bounds the children of ONE batch — it is
# no longer a process-wide cap. WORK_CONCURRENCY below is what bounds total load globally.
AGENT_CONCURRENCY: int = int(os.getenv("AGENT_CONCURRENCY", "3"))
# Ceiling on in-flight scenario/judge/fix work, applied by the Temporal worker as
# max_concurrent_activities. Every workflow on that worker draws from this one pool, so it
# is a genuinely global limit — stronger than the per-process asyncio semaphore it
# replaced. Without it, N concurrent agent tests would each open their own window onto the
# LLM and the agents under test.
#
# Set to 3 x AGENT_CONCURRENCY, so that even at maximum fan-out every agent gets 3
# concurrent scenarios rather than a token 1 or 2. Measured against the sample agents:
# median response time is flat from 1 to 9 concurrent requests (~0.9s) and only the tail
# starts moving at 12 (max 3.8s). Since the fair share means ONE agent never sees more
# than WORK_CONCURRENCY requests at a time, 9 keeps per-agent load inside that flat zone
# — which matters because load-induced timeouts would show up as the agent's failures,
# not ours. Lower it for a slower or more fragile agent under test.
WORK_CONCURRENCY: int = int(os.getenv("WORK_CONCURRENCY", "9"))

# How many workflow *decisions* a worker may process at once. This does NOT limit how many
# agent tests run — a workflow waiting on an activity holds no slot at all. Keep it
# generous: setting it low throttles the scheduling of work without capping the work
# itself, which starves concurrency instead of bounding it. WORK_CONCURRENCY is the knob
# that bounds actual load.
WORKFLOW_TASK_CONCURRENCY: int = int(os.getenv("WORKFLOW_TASK_CONCURRENCY", "100"))

# Rough $ per 1K tokens for the agent-under-test, used to estimate run cost.
# Default is a blended gpt-4o-mini rate; override per model via .env.
PRICE_PER_1K_TOKENS: float = float(os.getenv("PRICE_PER_1K_TOKENS", "0.0004"))

# --- Voice (Phase 2B: AI Caller) ---------------------------------------------
# STT/TTS models app.core.voice_caller uses to bridge a text scenario turn onto a real
# voice-contract endpoint. Same OpenAI vendor as every other model call in this app —
# no new provider. Defaults match sample_voice_bot's own defaults.
VOICE_STT_MODEL: str = os.getenv("VOICE_STT_MODEL", "whisper-1")
VOICE_TTS_MODEL: str = os.getenv("VOICE_TTS_MODEL", "tts-1")
VOICE_TTS_VOICE: str = os.getenv("VOICE_TTS_VOICE", "alloy")

# --- Voice (Phase 3A: Twilio, one call per turn) ------------------------------
# Twilio account credentials + the number AgentShield places outbound test calls
# from. PUBLIC_BASE_URL is AgentShield's OWN publicly reachable address (e.g. an
# ngrok URL in dev) — Twilio calls back to it (webhook + Media Stream), the reverse
# direction from every other transport, which always calls OUT to the agent.
TWILIO_ACCOUNT_SID: str = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN: str = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM_NUMBER: str = os.getenv("TWILIO_FROM_NUMBER", "")
PUBLIC_BASE_URL: str = os.getenv("PUBLIC_BASE_URL", "")
# Twilio turn-taking / call limits (seconds).
TWILIO_CALL_TIMEOUT_S: float = env_float("TWILIO_CALL_TIMEOUT_S", 60.0)
TWILIO_SILENCE_DURATION_S: float = env_float("TWILIO_SILENCE_DURATION_S", 1.5)
TWILIO_MAX_LISTEN_S: float = env_float("TWILIO_MAX_LISTEN_S", 20.0)

# --- Talking to the agent under test -----------------------------------------
# Per-request timeout for every call to an agent (HTTP, websocket, native_ws), seconds.
AGENT_TIMEOUT_S: float = env_float("AGENT_TIMEOUT_S", 30.0)
# Scripted scenarios: max tester turns per conversation.
MAX_TESTER_TURNS: int = env_int("MAX_TESTER_TURNS", 5)
# Dynamic (AI Caller) scenarios: default max exchanges when a scenario doesn't set one.
DYNAMIC_MAX_TURNS: int = env_int("DYNAMIC_MAX_TURNS", 6)
# native_ws: how long the agent must be quiet before its reply counts as finished, and the
# hard cap on one reply (seconds).
NATIVE_WS_SETTLE_S: float = env_float("NATIVE_WS_SETTLE_S", 4.0)
NATIVE_WS_AUDIO_QUIET_S: float = env_float("NATIVE_WS_AUDIO_QUIET_S", 1.0)
NATIVE_WS_MAX_OUTPUT_S: float = env_float("NATIVE_WS_MAX_OUTPUT_S", 120.0)

# --- Real-call analysis (call sources) ---------------------------------------
# Call sources themselves (URL, format, token) are set up per agent in the UI and saved in
# the database; only these generic limits live here.
# Per-request timeout when fetching recorded calls from a call source, seconds.
CALL_SOURCE_TIMEOUT_S: float = env_float("CALL_SOURCE_TIMEOUT_S", 20.0)
# Most calls one import may analyse, and the most recent calls listed for picking.
CALL_IMPORT_MAX_CALLS: int = env_int("CALL_IMPORT_MAX_CALLS", 50)
CALL_SOURCE_LIST_LIMIT: int = env_int("CALL_SOURCE_LIST_LIMIT", 60)
# How many calls are fetched from the call source at the same time during an import.
CALL_IMPORT_FETCH_CONCURRENCY: int = env_int("CALL_IMPORT_FETCH_CONCURRENCY", 5)
# How much of the agent's uploaded docs, and of its flow, the Judge and the fixer are given
# when grading a real call (characters). The docs stored on the agent may be longer.
CALL_JUDGE_DOCS_MAX_CHARS: int = env_int("CALL_JUDGE_DOCS_MAX_CHARS", 12000)
CALL_JUDGE_FLOW_MAX_CHARS: int = env_int("CALL_JUDGE_FLOW_MAX_CHARS", 8000)
# How much of a real call's per-turn trace summary the Judge sees (characters). Every
# agent turn gets one short line; only beyond this is the middle of the call dropped.
CALL_JUDGE_TRACE_MAX_CHARS: int = env_int("CALL_JUDGE_TRACE_MAX_CHARS", 8000)
# Most characters of docs kept per agent (matches the UI's knowledge upload limit).
AGENT_KNOWLEDGE_MAX_CHARS: int = env_int("AGENT_KNOWLEDGE_MAX_CHARS", 60000)

# --- Report storage (S3 / MinIO) ---------------------------------------------
# Each finished run's report is saved as a PDF in its tenant's bucket:
#   <tenant bucket>/<run's environment>/<S3_APP_PREFIX>/reports/run-<id>.pdf
# S3_BUCKET_PATTERN names the tenant bucket, `{tenant}` = the tenant's name (underscores
# become hyphens), e.g. "{tenant}-imports-nonprod" -> venice-imports-nonprod.
# Empty (the default) = reports are not saved as files.
# S3_ENDPOINT_URL empty = real AWS S3; set it for MinIO locally (http://localhost:9000).
# Credentials are NOT read here: boto3 finds them itself — AWS_ACCESS_KEY_ID /
# AWS_SECRET_ACCESS_KEY when set (local MinIO), otherwise the IAM role of the pod/instance.
S3_BUCKET_PATTERN: str = os.getenv("S3_BUCKET_PATTERN", "").strip()
if S3_BUCKET_PATTERN and "{tenant}" not in S3_BUCKET_PATTERN:
    raise ValueError(f"S3_BUCKET_PATTERN must contain {{tenant}}, got {S3_BUCKET_PATTERN!r}")
S3_ENDPOINT_URL: str = os.getenv("S3_ENDPOINT_URL", "").strip()
S3_REGION: str = os.getenv("AWS_REGION", "us-east-1").strip()
S3_APP_PREFIX: str = os.getenv("S3_APP_PREFIX", "agent-shield").strip().strip("/")

# --- Flow-based testing ------------------------------------------------------
FLOW_DEFAULT_MAX_SCENARIOS: int = env_int("FLOW_DEFAULT_MAX_SCENARIOS", 20)
FLOW_HARD_MAX_SCENARIOS: int = env_int("FLOW_HARD_MAX_SCENARIOS", 50)
# Scripts generated at once (one LLM call each) when "Run selected / Run all" prepares
# scenarios that have no saved script yet.
FLOW_SCRIPT_CONCURRENCY: int = env_int("FLOW_SCRIPT_CONCURRENCY", 4)

# --- Agent name mapping (mapping.yaml) -------------------------------
# Maps the internal agent identifier used in the repo (Domain.key, or the module name
# for the standalone sample_rag_bot) to the agent's actual / display name.
# Override with MAPPING_PATH to load it from elsewhere (e.g. a mounted ConfigMap).
MAPPING_PATH: str = os.getenv("MAPPING_PATH") or os.path.join(_REPO_ROOT, "mapping.yaml")


def _load_mapping_section(section: str) -> dict[str, str]:
    """One identifier -> text section of mapping.yaml, read once at import. A
    missing/invalid file is non-fatal: the section is then empty."""
    try:
        with open(MAPPING_PATH) as f:
            data = yaml.safe_load(f) or {}
        entries = data.get(section) or {}
        return {str(k): str(v) for k, v in entries.items()}
    except Exception as e:
        logging.getLogger(__name__).warning(
            "could not read %r from %s (%s); it is empty", section, MAPPING_PATH, e
        )
        return {}


AGENT_NAMES: dict[str, str] = _load_mapping_section("agents")
# What each sample agent does — seeded as its `agents.description`.
AGENT_DESCRIPTIONS: dict[str, str] = _load_mapping_section("descriptions")


def agent_display_name(key: str) -> str:
    """The agent's mapped name, falling back to the internal identifier if unmapped."""
    return AGENT_NAMES.get(key, key)


def agent_description(key: str) -> str:
    """The agent's mapped description, with a placeholder if unmapped."""
    return AGENT_DESCRIPTIONS.get(key, f"Sample agent '{key}'.")


# --- Customer inventory (inventory.yaml) -----------------------------
# Which agents are onboarded for each customer. Agent entries are the same internal
# identifiers used as mapping.yaml keys, so display names come from AGENT_NAMES.
# Override with INVENTORY_PATH to load it from elsewhere (e.g. a mounted ConfigMap).
INVENTORY_PATH: str = os.getenv("INVENTORY_PATH") or os.path.join(_REPO_ROOT, "inventory.yaml")


def _load_inventory() -> list[dict]:
    """Read inventory.yaml once at import. A missing/invalid file is non-fatal."""
    try:
        with open(INVENTORY_PATH) as f:
            data = yaml.safe_load(f) or {}
        customers = data.get("customers") or []
        return [
            {"name": str(c.get("name", "")), "agents": [str(a) for a in (c.get("agents") or [])]}
            for c in customers
        ]
    except Exception as e:
        logging.getLogger(__name__).warning(
            "could not read %s (%s); inventory is empty", INVENTORY_PATH, e
        )
        return []


INVENTORY: list[dict] = _load_inventory()


# Where the sample agents from sample_agents/ listen, keyed by the same internal
# identifier used in mapping.yaml / inventory.yaml. Used to seed their `agents` rows.
SAMPLE_AGENT_URLS: dict[str, str] = {
    "banking_bot": os.getenv("BANKING_BOT_URL", "http://localhost:8003/chat"),
    "hr_bot": os.getenv("HR_BOT_URL", "http://localhost:8004/chat"),
    "insurance_bot": os.getenv("INSURANCE_BOT_URL", "http://localhost:8005/chat"),
    "airline_bot": os.getenv("AIRLINE_BOT_URL", "http://localhost:8006/chat"),
    "telecom_bot": os.getenv("TELECOM_BOT_URL", "http://localhost:8007/chat"),
    "sample_rag_bot": SAMPLE_RAG_BOT_URL,
}
