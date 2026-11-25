"""AgentShield backend entrypoint: FastAPI app, CORS, and health/readiness probes."""
import logging

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import CORS_ALLOWED_ORIGINS, SEED_SAMPLE_DATA
from app.db_migrations import ensure_schema_current
from app.auth import log_auth_mode
from app.temporal.auth import CallerTokenMiddleware
from app.logging_config import configure_logging

configure_logging()
log = logging.getLogger(__name__)

app = FastAPI(title="AgentShield", version="0.1.0")

# Allowed browser origins come from CORS_ALLOWED_ORIGINS (the frontend's URL). The
# frontend sends no cookies, so credentials stay off — which also keeps "*" valid.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Remembers the request's bearer token so the API's Temporal client can sign workflow
# starts with it (app.temporal.auth). It checks nothing: require_token still does that.
app.add_middleware(CallerTokenMiddleware)


@app.on_event("startup")
def _startup() -> None:
    # The schema is applied by `alembic upgrade head` (run_all.sh / docker-compose / a
    # Kubernetes Job do it before starting the API). Refuse to start against an
    # out-of-date database rather than fail later on a missing column.
    log_auth_mode()
    ensure_schema_current()
    if SEED_SAMPLE_DATA:
        from app.core.adapter import seed_inventory, seed_sample_agent

        # The sample RAG agent first, then customers + their agents from inventory.yaml.
        seed_sample_agent()
        seed_inventory()
    else:
        log.info("SEED_SAMPLE_DATA is off — skipping sample agents and demo customers")


@app.get("/health")
def health() -> dict:
    """Liveness: the process is up and serving. Checks nothing else, on purpose — a
    database or Temporal outage must not get every API pod restarted."""
    return {"ok": True}


@app.get("/ready")
async def ready() -> JSONResponse:
    """Readiness: the database is reachable and migrated, and Temporal is reachable.
    503 until both are true, so traffic is only sent to a pod that can serve it."""
    from app.db_migrations import current_revision, head_revision
    from app.temporal.client import get_client

    checks: dict[str, str] = {}
    try:
        current, head = current_revision(), head_revision()
        checks["database"] = "ok" if current == head else f"schema at {current}, expected {head}"
    except Exception as e:  # noqa: BLE001 — report any failure as not ready
        checks["database"] = f"error: {e.__class__.__name__}"
    try:
        await get_client()
        checks["temporal"] = "ok"
    except Exception as e:  # noqa: BLE001
        checks["temporal"] = f"error: {e.__class__.__name__}"

    ok = all(v == "ok" for v in checks.values())
    return JSONResponse({"ok": ok, "checks": checks}, status_code=200 if ok else 503)


from app import auth  # noqa: E402
from app import access, environment  # noqa: E402
from app.routers import admin, agents, conversations, flows, imports, inventory, runs, twilio  # noqa: E402

# Every app route needs an API token (app/auth.py). /health, /ready and /twilio/* stay
# open: probes and Twilio's own callbacks can't send our token.
# Every protected router: a valid token, and URL ids only from the caller's own tenant and
# allowed environments (app.access).
_auth = [Depends(auth.require_token), Depends(access.check_path_access)]
app.include_router(auth.router)
app.include_router(environment.router, dependencies=_auth)
app.include_router(runs.router, dependencies=_auth)
app.include_router(agents.router, dependencies=_auth)
app.include_router(conversations.router, dependencies=_auth)
app.include_router(inventory.router, dependencies=_auth)
app.include_router(twilio.router)
app.include_router(flows.router, dependencies=_auth)
app.include_router(imports.router, dependencies=_auth)
app.include_router(admin.router, dependencies=[*_auth, Depends(admin.require_admin)])
