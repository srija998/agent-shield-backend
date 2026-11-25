"""Which environment of the agent under test a request is about (dev / qa / uat ...).

The UI sends it as the X-AgentShield-Env header on every call. Routers take it with
`env: str = Depends(current_environment)`; a missing header means DEFAULT_ENVIRONMENT, so
callers that predate environments keep working unchanged. AgentShield keeps one database:
the environment only selects which rows (connection, knowledge, test cases, flows, call
source, runs) a request reads and writes.
"""
from fastapi import APIRouter, Header, HTTPException

from app.config import DEFAULT_ENVIRONMENT, ENVIRONMENTS

HEADER = "X-AgentShield-Env"

router = APIRouter(tags=["environments"])


def check_environment(name: str | None) -> str:
    """`name` if it is a configured environment, else ValueError. Empty = the default."""
    env = (name or "").strip().lower() or DEFAULT_ENVIRONMENT
    if env not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {name!r}; expected one of {', '.join(ENVIRONMENTS)}")
    return env


def current_environment(
    x_agentshield_env: str | None = Header(default=None, alias=HEADER),
) -> str:
    """FastAPI dependency: the request's environment (400 for an unknown one)."""
    try:
        return check_environment(x_agentshield_env)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def path_environment(env: str) -> str:
    """An environment named in a URL path, checked the same way (400 if unknown)."""
    try:
        return check_environment(env)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/environments")
def list_environments() -> dict:
    """The environments the UI's switcher offers, and the one used when none is chosen."""
    return {"environments": ENVIRONMENTS, "default": DEFAULT_ENVIRONMENT}
