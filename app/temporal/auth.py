"""API-token check for workflows started through Temporal.

The HTTP API checks `Authorization: Bearer <token>` on every request (app.auth). Anyone
who can reach the Temporal server can start a workflow without going through the API, so
the worker checks the same tokens itself, before any protected workflow does any work.

How it fits together:

    caller (API or Maya's loop)                     worker
    ───────────────────────────                     ──────
    AgentShieldAuthInterceptor                      AuthWorkerInterceptor
      signs "v1|<workflow id>|<time>" with            on start of every protected workflow:
      the API token and puts the signature            runs the verify_caller activity, which
      in the `agentshield-auth` header  ───────►      checks the signature against
                                                      API_TOKENS / API_TOKEN_HASHES (same
                                                      list as the HTTP login). Bad or
                                                      missing → the workflow fails with
                                                      "Unauthorized", nothing runs.

Why a signature and not the token itself: Temporal stores headers and inputs in workflow
history, which anyone with Temporal UI access can read. The signature does not reveal the
token, and it only works for the one workflow id it names and within a few minutes of the
time it names, so copying it out of history gets nobody anything.

Why an activity does the check: workflow code must make the same decisions every time
Temporal replays it, and the token list is outside configuration that can change. An
activity's result is recorded once and replayed, so the decision is stable.

Child workflows are checked too. Otherwise anyone could skip the check by starting
AgentShield's workflows from a small workflow of their own. A protected workflow passes
its header on to the children it starts, and every check is made against the ROOT of the
chain (the workflow that started it all), whose id, run id and start time Temporal
records itself, so a caller cannot fake them: the proof must name the root's workflow id
and be made within TEMPORAL_AUTH_MAX_SKEW_S of the root's start.

When API_TOKENS and API_TOKEN_HASHES are both empty (local dev), the check lets
everything through, exactly like the HTTP login.
"""
import contextvars
import time
from datetime import timedelta
from typing import Any

import temporalio.client
import temporalio.converter
import temporalio.worker
from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

HEADER = "agentshield-auth"
PROOF_VERSION = "v1"
PATCH_ID = "agentshield-caller-auth-v1"

# Workflows that do real work and therefore need a valid token when started directly.
# The health/probe workflows in app.temporal.health are left out: they touch nothing.
PROTECTED_WORKFLOWS = frozenset({
    # Registered workflow names (what Temporal reports as the workflow type).
    "agentshield", "RunGroupWorkflow", "AgentTestWorkflow", "CallAnalysisWorkflow",
})

# The caller's bearer token for the current HTTP request, set by CallerTokenMiddleware so
# the API's Temporal client can sign with it without every router passing it along.
caller_token: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agentshield_caller_token", default=None
)


# ---------------------------------------------------------------------------
# HTTP side: remember the request's token
# ---------------------------------------------------------------------------
class CallerTokenMiddleware:
    """ASGI middleware that stores the request's bearer token in `caller_token`.

    It checks nothing — app.auth.require_token still decides whether the request is
    allowed. This only makes the already-checked token available when the request goes
    on to start a workflow. A plain ASGI middleware (not BaseHTTPMiddleware) so the value
    is visible inside the endpoint.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        token = None
        for name, value in scope.get("headers") or []:
            if name == b"authorization":
                scheme, _, rest = value.decode("latin-1").partition(" ")
                if scheme.lower() == "bearer" and rest.strip():
                    token = rest.strip()
                break
        reset = caller_token.set(token)
        try:
            await self.app(scope, receive, send)
        finally:
            caller_token.reset(reset)


# ---------------------------------------------------------------------------
# Caller side: sign and attach
# ---------------------------------------------------------------------------
def _message(workflow_id: str, ts: int) -> str:
    return f"{PROOF_VERSION}|{workflow_id}|{ts}"


def make_proof(token: str, workflow_id: str, now: float | None = None) -> dict:
    """The `agentshield-auth` header value for starting `workflow_id` with `token`."""
    from app.auth import sign_with_token

    ts = int(time.time() if now is None else now)
    return {
        "v": PROOF_VERSION,
        "wf": workflow_id,
        "ts": ts,
        "sig": sign_with_token(token, _message(workflow_id, ts)),
    }


class AgentShieldAuthInterceptor(temporalio.client.Interceptor):
    """Client interceptor: signs every workflow start with an AgentShield API token.

    The API uses it with no argument and signs with the current request's token. A
    separate caller such as Maya's loop passes its own token::

        client = await Client.connect(
            address, interceptors=[AgentShieldAuthInterceptor(token="...")])

    With no token available the start goes out unsigned, which a worker with auth on
    rejects.
    """

    def __init__(self, token: str | None = None):
        self._token = token

    def intercept_client(
        self, next: temporalio.client.OutboundInterceptor
    ) -> temporalio.client.OutboundInterceptor:
        return _AuthOutbound(next, self)

    def current_token(self) -> str | None:
        return self._token or caller_token.get()


class _AuthOutbound(temporalio.client.OutboundInterceptor):
    def __init__(self, next: temporalio.client.OutboundInterceptor, root: AgentShieldAuthInterceptor):
        super().__init__(next)
        self._root = root

    async def start_workflow(self, input: temporalio.client.StartWorkflowInput) -> Any:
        token = self._root.current_token()
        if token:
            payload = temporalio.converter.default().payload_converter.to_payloads(
                [make_proof(token, input.id)]
            )[0]
            input.headers = {**input.headers, HEADER: payload}
        return await super().start_workflow(input)


# ---------------------------------------------------------------------------
# Worker side: verify before running
# ---------------------------------------------------------------------------
class Unauthorized(Exception):
    """The proof is missing or does not match a configured token."""


def check_proof(proof: dict | None, root_workflow_id: str, root_started_at: float,
                max_skew_s: float) -> str:
    """The token name behind a valid proof. Raises Unauthorized otherwise."""
    return proof_caller(proof, root_workflow_id, root_started_at, max_skew_s).name


def proof_caller(proof: dict | None, root_workflow_id: str, root_started_at: float,
                 max_skew_s: float):
    """Who made a valid proof (app.auth.Caller: an admin, or a tenant's token with its
    environments). Raises Unauthorized otherwise.

    `root_workflow_id` and `root_started_at` come from Temporal itself, never from the
    caller: the chain's root workflow (the workflow itself when nothing started it).
    """
    from app.auth import ANONYMOUS, auth_enabled, caller_from_signature

    if not auth_enabled():
        return ANONYMOUS
    if not isinstance(proof, dict) or proof.get("v") != PROOF_VERSION:
        raise Unauthorized("missing AgentShield API token")
    if proof.get("wf") != root_workflow_id:
        raise Unauthorized("API token proof was made for a different workflow")
    try:
        ts = int(proof["ts"])
    except (KeyError, TypeError, ValueError):
        raise Unauthorized("API token proof has no valid time") from None
    if abs(root_started_at - ts) > max_skew_s:
        raise Unauthorized("API token proof is too old or from the future")
    caller = caller_from_signature(_message(root_workflow_id, ts), str(proof.get("sig", "")))
    if caller is None:
        raise Unauthorized("invalid AgentShield API token")
    return caller


async def _root_start_time(workflow_id: str, run_id: str) -> float:
    """When Temporal started that exact workflow run, as a Unix timestamp."""
    from app.temporal.client import get_client

    client = await get_client()
    desc = await client.get_workflow_handle(workflow_id, run_id=run_id).describe()
    return desc.start_time.timestamp()


@activity.defn
async def verify_caller(proof: dict | None, root_workflow_id: str, root_run_id: str) -> dict:
    """Check the caller's token proof; returns who the caller is (app.auth.Caller as a
    dict: name, admin or tenant, allowed environments).

    Async: it asks the Temporal server when the root workflow started. Failing is
    non-retryable: a wrong token stays wrong.
    """
    from app.auth import ANONYMOUS, auth_enabled
    from app.config import TEMPORAL_AUTH_MAX_SKEW_S

    info = activity.info()
    if not auth_enabled():
        return ANONYMOUS.to_dict()
    try:
        started_at = await _root_start_time(root_workflow_id, root_run_id)
        caller = proof_caller(proof, root_workflow_id, started_at, TEMPORAL_AUTH_MAX_SKEW_S)
    except Unauthorized as e:
        activity.logger.warning("refused %s %s: %s", info.workflow_type, info.workflow_id, e)
        raise ApplicationError(str(e), type="Unauthorized", non_retryable=True) from None
    activity.logger.info("%s %s started by %s", info.workflow_type, info.workflow_id, caller.name)
    return caller.to_dict()


# Kept here rather than in app.temporal.policies so this module does not import the
# policies module (which imports this one). policies.py registers it under this name.
VERIFY_CALLER_OPTIONS: dict[str, Any] = {
    "start_to_close_timeout": timedelta(seconds=10),
    "schedule_to_close_timeout": timedelta(seconds=60),
    # idempotency: reads configuration and one workflow description, writes nothing.
    # Retried for worker/server hiccups; Unauthorized is raised non-retryable.
    "retry_policy": RetryPolicy(
        initial_interval=timedelta(seconds=1),
        maximum_attempts=3,
        non_retryable_error_types=["ValueError", "KeyError", "TypeError", "AttributeError"],
    ),
}


# Where the verified caller is left on the workflow object (see _AuthWorkflowInbound).
CALLER_ATTR = "_agentshield_caller"


class AuthWorkerInterceptor(temporalio.worker.Interceptor):
    """Worker interceptor: runs verify_caller first for every protected workflow, and
    passes the caller's header on to the child workflows it starts."""

    def workflow_interceptor_class(
        self, input: temporalio.worker.WorkflowInterceptorClassInput
    ) -> type[temporalio.worker.WorkflowInboundInterceptor]:
        return _AuthWorkflowInbound


class _AuthWorkflowInbound(temporalio.worker.WorkflowInboundInterceptor):
    def init(self, outbound: temporalio.worker.WorkflowOutboundInterceptor) -> None:
        self._header = None
        super().init(_AuthWorkflowOutbound(outbound, self))

    async def execute_workflow(self, input: temporalio.worker.ExecuteWorkflowInput) -> Any:
        info = workflow.info()
        self._header = input.headers.get(HEADER)
        # workflow.patched: workflows that were already running before this check was
        # deployed have no verify_caller step in their history, and replaying them with a
        # new step would fail them. patched() is False only while replaying such a
        # workflow; every workflow started after the deploy is checked.
        if info.workflow_type in PROTECTED_WORKFLOWS and workflow.patched(PATCH_ID):
            proof = (
                workflow.payload_converter().from_payloads([self._header], [dict])[0]
                if self._header is not None else None
            )
            root_id, root_run = (
                (info.root.workflow_id, info.root.run_id) if info.root is not None
                else (info.workflow_id, info.run_id)
            )
            caller = await workflow.execute_activity(
                verify_caller, args=[proof, root_id, root_run], **VERIFY_CALLER_OPTIONS,
            )
            # Who started it, for the workflow to apply the same tenant / environment
            # rules as the HTTP API (AgentShieldTestWorkflow passes it to its batch setup).
            setattr(workflow.instance(), CALLER_ATTR, caller)
        return await super().execute_workflow(input)


class _AuthWorkflowOutbound(temporalio.worker.WorkflowOutboundInterceptor):
    def __init__(self, next: temporalio.worker.WorkflowOutboundInterceptor,
                 inbound: _AuthWorkflowInbound):
        super().__init__(next)
        self._inbound = inbound

    def start_child_workflow(self, input: temporalio.worker.StartChildWorkflowInput):
        if self._inbound._header is not None:
            input.headers = {**input.headers, HEADER: self._inbound._header}
        return super().start_child_workflow(input)
