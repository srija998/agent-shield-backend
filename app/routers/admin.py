"""/admin API — tenants and API tokens. Admin tokens only (app.main adds require_admin).

An admin creates a token for one tenant and the environments it may test in (dev / qa /
uat), with an optional expiry, or another admin token. The token itself is returned ONCE,
on create; only its SHA-256 fingerprint is stored. Revoking takes effect on the next request.
"""
import secrets
from datetime import datetime, time, timezone

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import Caller, hash_token, request_caller
from app.config import ENVIRONMENTS
from app.db import (
    get_api_token,
    get_tenant,
    insert_api_token,
    list_api_tokens,
    list_tenants,
    now_iso,
    save_tenant,
    update_api_token,
)

# Same format as scripts/create_api_token.py.
TOKEN_PREFIX = "ash_"


def require_admin(caller: Caller = Depends(request_caller)) -> Caller:
    """Router dependency: only admin tokens may manage tenants and tokens."""
    if not caller.is_admin:
        raise HTTPException(status_code=403, detail="only an admin token can do this")
    return caller


router = APIRouter(prefix="/admin", tags=["admin"])


class TenantIn(BaseModel):
    name: str


class TokenIn(BaseModel):
    name: str
    # An admin token has every tenant and environment; otherwise give both.
    is_admin: bool = False
    tenant_id: int | None = None
    environments: list[str] = []
    # ISO date ("2026-12-31", meaning the end of that day UTC) or datetime; None = never.
    expires_at: str | None = None


class TokenUpdate(BaseModel):
    name: str | None = None
    is_admin: bool | None = None
    tenant_id: int | None = None
    environments: list[str] | None = None
    expires_at: str | None = None


# ---- tenants -----------------------------------------------------------------------------

def _clean_name(name: str, what: str) -> str:
    name = " ".join(name.split())
    if not name:
        raise HTTPException(status_code=422, detail=f"give the {what} a name")
    return name


def _save_tenant(name: str, tenant_id: int | None = None) -> dict:
    try:
        return dict(save_tenant(_clean_name(name, "tenant"), tenant_id))
    except psycopg.errors.UniqueViolation:
        raise HTTPException(status_code=409, detail=f"a tenant named '{name.strip()}' already exists")


@router.get("/tenants")
def get_tenants() -> dict:
    return {"tenants": [dict(t) for t in list_tenants()]}


@router.post("/tenants")
def create_tenant(body: TenantIn) -> dict:
    return _save_tenant(body.name)


@router.patch("/tenants/{tenant_id}")
def rename_tenant(tenant_id: int, body: TenantIn) -> dict:
    if get_tenant(tenant_id) is None:
        raise HTTPException(status_code=404, detail=f"tenant {tenant_id} not found")
    return _save_tenant(body.name, tenant_id)


# ---- tokens ------------------------------------------------------------------------------

def _public(row: dict) -> dict:
    """A token as the admin screen shows it: never the token or its fingerprint."""
    return {k: row[k] for k in (
        "id", "name", "is_admin", "tenant_id", "tenant_name", "environments",
        "expires_at", "last_used_at", "revoked_at", "created_at",
    )}


def _expiry(value: str | None) -> str | None:
    """An ISO date or datetime as a UTC ISO timestamp (a date = the end of that day)."""
    if not value:
        return None
    try:
        if len(value.strip()) == 10:
            when = datetime.combine(datetime.fromisoformat(value.strip()).date(), time.max, timezone.utc)
        else:
            when = datetime.fromisoformat(value.strip())
            when = when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
    except ValueError:
        raise HTTPException(status_code=422, detail=f"expires_at is not a date: {value!r}")
    return when.isoformat()


def _scope(is_admin: bool, tenant_id: int | None, environments: list[str]) -> tuple[int | None, list[str]]:
    """Check a token's tenant and environments. Admins: no tenant, every environment."""
    if is_admin:
        return None, list(ENVIRONMENTS)
    if tenant_id is None or get_tenant(tenant_id) is None:
        raise HTTPException(status_code=422, detail="pick the tenant this token is for")
    envs = [e for e in ENVIRONMENTS if e in set(environments)]
    unknown = set(environments) - set(ENVIRONMENTS)
    if unknown or not envs:
        raise HTTPException(
            status_code=422,
            detail=f"environments must be one or more of {', '.join(ENVIRONMENTS)}",
        )
    return tenant_id, envs


@router.get("/tokens")
def get_tokens() -> dict:
    return {"tokens": [_public(t) for t in list_api_tokens()]}


@router.post("/tokens")
def create_token(body: TokenIn) -> dict:
    """Create a token. The response carries the token itself — shown once, never again."""
    tenant_id, envs = _scope(body.is_admin, body.tenant_id, body.environments)
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    row = insert_api_token(
        _clean_name(body.name, "token"), hash_token(token), tenant_id, body.is_admin, envs,
        _expiry(body.expires_at),
    )
    return {**_public(row), "token": token}


@router.patch("/tokens/{token_id}")
def edit_token(token_id: int, body: TokenUpdate) -> dict:
    """Change a token's name, admin flag, tenant, environments or expiry."""
    row = get_api_token(token_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"token {token_id} not found")
    sent = body.model_dump(exclude_unset=True)
    fields: dict = {}
    if "name" in sent:
        fields["name"] = _clean_name(body.name or "", "token")
    if "expires_at" in sent:
        fields["expires_at"] = _expiry(body.expires_at)
    if {"is_admin", "tenant_id", "environments"} & sent.keys():
        is_admin = row["is_admin"] if body.is_admin is None else body.is_admin
        tenant_id, envs = _scope(
            is_admin,
            sent.get("tenant_id", row["tenant_id"]),
            row["environments"] if body.environments is None else body.environments,
        )
        fields.update(is_admin=is_admin, tenant_id=tenant_id, environments=envs)
    return _public(update_api_token(token_id, fields))


@router.post("/tokens/{token_id}/revoke")
def revoke_token(token_id: int) -> dict:
    """Refuse the token from its next request on. Cannot be undone — create a new one."""
    row = get_api_token(token_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"token {token_id} not found")
    if row["revoked_at"]:
        return _public(row)
    return _public(update_api_token(token_id, {"revoked_at": now_iso()}))
