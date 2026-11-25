"""Tenant access: a token sees only its own tenant's data (admins see every tenant).

Everything AgentShield stores hangs off an agent, and every agent has a tenant
(agents.tenant_id), so one check covers all of it:

  * check_path_access — a router dependency (app.main) that looks at the ids in the URL
    (agent_id, run_id, group_id, flow_id, customer_agent_id, conversation_id), and
    answers 404 for another tenant's data and 403 for an environment the token may not use.
  * current_tenant    — the tenant a request works in: the token's own, or for an admin the
    one picked with the X-AgentShield-Tenant header (none = every tenant).
  * owned             — whether an agent row belongs to that tenant; used to filter lists
    and ids sent in request bodies.
"""
from fastapi import Depends, Header, HTTPException, Request

from app.auth import Caller, request_caller
from app.db import access_scope, get_tenant

TENANT_HEADER = "X-AgentShield-Tenant"
_SCOPED_PARAMS = ("agent_id", "run_id", "group_id", "flow_id", "customer_agent_id", "conversation_id")


def current_tenant(
    x_agentshield_tenant: str | None = Header(default=None, alias=TENANT_HEADER),
    caller: Caller = Depends(request_caller),
) -> int | None:
    """The tenant this request works in; None = every tenant (an admin who picked none)."""
    if not caller.is_admin:
        return caller.tenant_id
    if not x_agentshield_tenant:
        return None
    try:
        tenant_id = int(x_agentshield_tenant)
    except ValueError:
        tenant_id = None
    if tenant_id is None or get_tenant(tenant_id) is None:
        raise HTTPException(status_code=400, detail=f"unknown tenant {x_agentshield_tenant!r}")
    return tenant_id


def owned(row: dict | None, tenant_id: int | None) -> bool:
    """Whether `row` (an agent, or anything carrying its agent's tenant_id) is visible in
    `tenant_id`. Every row is visible when no tenant is picked."""
    if row is None or tenant_id is None:
        return True
    return row.get("tenant_id", row.get("agent_tenant_id")) in (None, tenant_id)


def check_path_access(
    request: Request,
    caller: Caller = Depends(request_caller),
    tenant_id: int | None = Depends(current_tenant),
) -> None:
    """Router dependency: refuse ids in the URL that belong to another tenant (404, as if
    they did not exist) or to an environment the token may not use (403)."""
    if caller.is_admin and tenant_id is None:
        return  # an admin working across every tenant may open anything
    for param in _SCOPED_PARAMS:
        raw = request.path_params.get(param)
        if raw is None or not str(raw).isdigit():
            continue
        for row in access_scope(param, int(raw)):
            if tenant_id is not None and row["tenant_id"] != tenant_id:
                raise HTTPException(status_code=404, detail=f"{param.removesuffix('_id')} {raw} not found")
            if row["environment"] and not caller.allows(row["environment"]):
                raise HTTPException(
                    status_code=403, detail=f"this token is not allowed in {row['environment']}"
                )
