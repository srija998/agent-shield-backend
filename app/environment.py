"""Which environment of the agent under test a request is about (dev / qa / uat ...).

The UI sends it as the X-AgentShield-Env header on every call. Routers take it with
`env: str = Depends(current_environment)`; a missing header means DEFAULT_ENVIRONMENT, so
callers that predate environments keep working unchanged. AgentShield keeps one database:
the environment only selects which rows (connection, knowledge, test cases, flows, call
source, runs) a request reads and writes.
"""
from fastapi import APIRouter, Depends, Header, HTTPException

from app.auth import Caller, request_caller
from app.config import DEFAULT_ENVIRONMENT, ENVIRONMENTS

HEADER = "X-AgentShield-Env"

router = APIRouter(tags=["environments"])


def check_environment(name: str | None) -> str:
    """`name` if it is a configured environment, else ValueError. Empty = the default."""
    env = (name or "").strip().lower() or DEFAULT_ENVIRONMENT
    if env not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {name!r}; expected one of {', '.join(ENVIRONMENTS)}")
    return env


def require_allowed(caller: Caller, env: str) -> str:
    """`env` if the caller's token may use it, else 403."""
    if not caller.allows(env):
        raise HTTPException(status_code=403, detail=f"this token is not allowed in {env}")
    return env


def current_environment(
    x_agentshield_env: str | None = Header(default=None, alias=HEADER),
    caller: Caller = Depends(request_caller),
) -> str:
    """FastAPI dependency: the request's environment — 400 for an unknown one, 403 for one
    the caller's token may not use. Without the header: the default environment, or the
    token's first allowed one when it may not use the default."""
    if not x_agentshield_env and not caller.allows(DEFAULT_ENVIRONMENT):
        allowed = caller.allowed_environments()
        if allowed:
            return allowed[0]
    try:
        env = check_environment(x_agentshield_env)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return require_allowed(caller, env)


def path_environment(env: str) -> str:
    """An environment named in a URL path, checked the same way (400 if unknown)."""
    try:
        return check_environment(env)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/environments")
def list_environments(caller: Caller = Depends(request_caller)) -> dict:
    """The environments the UI's switcher offers — only those the caller's token may use —
    and the one used when none is chosen."""
    allowed = caller.allowed_environments()
    default = DEFAULT_ENVIRONMENT if DEFAULT_ENVIRONMENT in allowed else (allowed[0] if allowed else None)
    return {"environments": allowed, "default": default}
