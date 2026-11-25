"""Real-call analysis API — connect ANY platform's call log, list its calls, import some.

    POST   /call-sources/detect                   fetch a sample (or use a pasted example call),
                                                  work out the JSON layout, preview it redacted
    GET    /call-sources                          every connected source, with its agent
    POST   /call-sources/agents                   NEW agent + its call source in one step
                                                  (connection checked first; nothing saved if it fails)
    GET    /agents/{id}/call-source               the agent's call source (token never returned)
    PUT    /agents/{id}/call-source               create / update it (omit token to keep it)
    DELETE /agents/{id}/call-source
    POST   /agents/{id}/call-source/test          try a connection without saving it
    GET    /agents/{id}/call-source/calls?limit=  recent calls, mapped summary fields only
    POST   /imports {agent_id, call_ids}          fetch + redact + store, then analyse -> run_id

There is nothing platform-specific here: every source is a base URL + token + two paths +
a field mapping (app.core.call_sources.json_api). The import itself (fetch, redact, store)
runs inside the request so a bad token or unavailable redaction is reported immediately and
nothing is written; the analysis (judge -> explain -> group -> score) is a Temporal
workflow, polled like any run.
"""
import asyncio
import json
import logging
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.access import current_tenant, owned
from app.environment import current_environment

from app.config import (
    AGENT_KNOWLEDGE_MAX_CHARS,
    CALL_IMPORT_MAX_CALLS,
    CALL_SOURCE_LIST_LIMIT,
    TEMPORAL_TASK_QUEUE,
    WORK_CONCURRENCY,
)
from app.core.adapter import DEFAULT_REQUEST_TEMPLATE
from app.core.call_import import _allow_words, import_calls
from app.core.call_sources import (
    CALL_LOG_KIND,
    CallSourceError,
    clean_headers,
    json_api,
    public_headers,
    source_from_row,
    valid_call_id,
)
from app.core.redact import RedactionUnavailable, redact_call
from app.db import (
    delete_call_source,
    get_agent,
    get_agent_environment,
    get_agent_by_name_and_kind,
    get_call_source_for_agent,
    imported_call_history,
    insert_agent,
    insert_agent_flow,
    list_call_sources,
    set_agent_environment,
    set_agent_knowledge,
    update_run,
    upsert_call_source,
)
from app.routers.flows import parse_uploaded_flow
from app.temporal.client import get_client
from app.temporal.workflows import CallAnalysisInput, CallAnalysisWorkflow

log = logging.getLogger(__name__)
router = APIRouter(tags=["imports"])

# How many calls / turns the detection preview shows.
PREVIEW_CALLS = 5
PREVIEW_TURNS = 6
# Most characters accepted for a pasted example call.
EXAMPLE_CALL_MAX_CHARS = 2_000_000


class Connection(BaseModel):
    """Where a platform's call log is. Token omitted = use the agent's saved one."""
    base_url: str
    token: str | None = None
    list_path: str
    call_path: str
    # Extra request headers the platform needs (e.g. X-Tenant). An empty value keeps the
    # saved value for that header; a header left out is removed.
    headers: dict[str, str | None] = {}


class CallSourceIn(Connection):
    name: str = ""
    # The confirmed field mapping (from POST /call-sources/detect, possibly corrected).
    mapping: dict


class DetectIn(Connection):
    # An existing agent whose saved token may be used when `token` is omitted.
    agent_id: int | None = None
    # Optional: one call's JSON pasted by the tester, used instead of fetching one. Only
    # read to learn the layout — never stored.
    example_call: str | None = None
    # Given = skip detection and just preview with this (corrected) mapping.
    mapping: dict | None = None
    # Extra words that mark the agent's speaker label (e.g. the agent's name).
    agent_name: str | None = None


class AgentDoc(BaseModel):
    """A file's text, read in the browser (same convention as POST /agents/{id}/knowledge)."""
    name: str
    text: str


class NewCallAgent(BaseModel):
    """An agent added only to analyse its recorded calls — no endpoint to crash-test."""
    agent_name: str
    # What the agent does. Optional, but the Judge grades each call against it.
    description: str = ""
    modality: str = "voice"
    source: CallSourceIn
    # Optional reference material the Judge grades real calls against: the agent's docs
    # (facts it must state correctly) and/or its flow (steps it must follow). Up to two
    # files in all, at most one of them a flow.
    docs: list[AgentDoc] = []
    flow: AgentDoc | None = None


class ImportCalls(BaseModel):
    agent_id: int
    call_ids: list[str]


def _public(row: dict | None) -> dict | None:
    """A call source as the UI may see it: everything but the token itself."""
    if not row:
        return None
    r = source_from_row(row)
    token = r.get("token") or ""
    return {
        "id": r["id"],
        "agent_id": r["agent_id"],
        "name": r["name"],
        "base_url": r["base_url"],
        "list_path": r["list_path"],
        "call_path": r["call_path"],
        "mapping": r["mapping"],
        "headers": public_headers(r["headers"]),
        "has_token": bool(token),
        "token_hint": token[-4:] if len(token) >= 12 else "",
        "updated_at": r["updated_at"],
        "environment": r.get("environment") or "dev",
    }


def _agent_or_404(agent_id: int, tenant: int | None = None) -> dict:
    """The agent, or 404 (also for another tenant's agent)."""
    agent = get_agent(agent_id)
    if agent is None or not owned(agent, tenant):
        raise HTTPException(status_code=404, detail=f"agent {agent_id} not found")
    return dict(agent)


def _http(e: CallSourceError) -> HTTPException:
    return HTTPException(status_code=e.status, detail=e.message)


def _clean_connection(
    body: Connection, saved_token: str | None = None, saved_headers: dict | None = None
) -> dict:
    """Validated base URL, paths, headers and token ("Bearer " stripped; saved token and
    saved header values as fallbacks)."""
    url = body.base_url.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise CallSourceError("base URL must start with http:// or https://", 400)
    list_path, call_path = json_api.validate_paths(body.list_path, body.call_path)
    token = (body.token or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    return {
        "base_url": url, "list_path": list_path, "call_path": call_path,
        "token": token or saved_token or None, "new_token": token or None,
        "headers": clean_headers(body.headers, saved_headers),
        "host": parsed.netloc,
    }


def _saved(agent_id: int | None, env: str) -> tuple[str | None, dict]:
    """The agent's saved token and extra headers in `env` (fallbacks for omitted values).
    Never another environment's: a QA source must not quietly reuse dev's token."""
    if agent_id is None:
        return None, {}
    row = get_call_source_for_agent(agent_id, env)
    if not row:
        return None, {}
    r = source_from_row(row)
    return r.get("token") or None, r["headers"]


async def _check_source(conn: dict, mapping: dict) -> int:
    """List calls with this mapping (raises CallSourceError). Returns how many it saw."""
    source = {**conn, "mapping": json_api.validate_mapping(mapping)}
    return len(await json_api.list_calls(source, PREVIEW_CALLS))


def _paths(obj, limit: int = 200) -> list[str]:
    """Every dot-path in a JSON object (names only, never values) — suggestions for the
    mapping inputs."""
    return [p for p, _ in json_api._walk(obj, max_depth=4)][:limit]


@router.post("/call-sources/detect")
async def detect_format(
    body: DetectIn, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    """Learn a platform's call-log layout from its own data, and preview the result.

    Fetches the call list (and one call, unless an example call was pasted), works out
    where the calls, turns, speaker and text are, and returns the mapping with a preview
    whose text is already REDACTED — no raw call content goes back to the browser.
    """
    agent = _agent_or_404(body.agent_id, tenant) if body.agent_id is not None else {}
    try:
        conn = _clean_connection(body, *_saved(body.agent_id, env))
        if not conn["token"]:
            raise CallSourceError("a token is required", 400)
        warnings: list[str] = []

        list_payload = await json_api.fetch_list(conn, PREVIEW_CALLS)
        if body.mapping:
            json_api.validate_mapping(body.mapping)
            list_map, call_map = body.mapping["list"], body.mapping["call"]
        else:
            list_map, w = json_api.detect_list(list_payload)
            warnings += w
            call_map = None
        rows = json_api.rows_from_list(list_payload, {"list": list_map}) if list_map else []
        summaries = [s for s in (json_api.summarize(r, {"list": list_map}) for r in rows) if s] if list_map else []

        if body.example_call and body.example_call.strip():
            if len(body.example_call) > EXAMPLE_CALL_MAX_CHARS:
                raise CallSourceError("the example call is too large", 400)
            try:
                call_payload = json.loads(body.example_call)
            except ValueError as e:
                raise CallSourceError(f"the example call isn't valid JSON ({e})", 400) from e
            sample_id = "example"
        elif summaries:
            sample_id = summaries[0]["id"]
            call_payload = await json_api.get_call(conn, sample_id)
        else:
            raise CallSourceError(
                "the call list came back empty, so there's no call to learn the format from — "
                "paste an example call instead",
                422,
            )

        speaker_values: list[str] = []
        if call_map is None:
            agent_words = {w for w in str(body.agent_name or agent.get("name") or "").split() if len(w) >= 3}
            call_map, w, speaker_values = json_api.detect_call(call_payload, agent_words)
            warnings += w
        else:
            turns = json_api.get_path(call_payload, call_map.get("turns")) or []
            speaker_values = list(dict.fromkeys(
                str(json_api.get_path(t, call_map.get("speaker"))) for t in turns
                if isinstance(t, dict) and json_api.get_path(t, call_map.get("speaker")) is not None
            ))

        mapping = {"list": list_map, "call": call_map}
        call_preview = None
        if call_map and call_map.get("turns") is not None and call_map.get("speaker") and call_map.get("text"):
            normalized = json_api.normalize(call_payload, sample_id, {"call": {**call_map, "agent_values": call_map.get("agent_values") or []}})
            redacted = await asyncio.to_thread(redact_call, normalized, _allow_words({"name": body.agent_name or agent.get("name")}))
            call_preview = {
                "id": sample_id,
                "facts": {k: redacted.get(k) for k in ("started_at", "flow", "flow_version", "direction", "language", "transport")},
                "outcome": redacted.get("outcome"),
                "turn_count": len(redacted["turns"]),
                "agent_turns": sum(1 for t in redacted["turns"] if t["role"] == "agent"),
                "turns": [{"role": t["role"], "text": t["text"]} for t in redacted["turns"][:PREVIEW_TURNS]],
                "fields": [{"key": f["key"], "value": f["value"], "status": f["status"]} for f in redacted["fields"][:10]],
            }
            if call_preview["turn_count"] and not call_preview["agent_turns"]:
                warnings.append("no turn is marked as the agent — choose the agent's speaker label")
    except CallSourceError as e:
        raise _http(e) from e
    except RedactionUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    ok = bool(list_map and call_preview and call_preview["agent_turns"])
    return {
        "ok": ok,
        "mapping": mapping,
        "warnings": warnings,
        "speaker_values": speaker_values,
        "list_preview": summaries[:PREVIEW_CALLS],
        "call_preview": call_preview,
        "suggestions": {
            "list": _paths(list_payload),
            "list_item": _paths(rows[0]) if rows else [],
            "call": _paths(call_payload),
            "turn": sorted({k for t in (json_api.get_path(call_payload, (call_map or {}).get("turns")) or []) if isinstance(t, dict) for k in t}),
        },
    }


@router.get("/call-sources")
def all_sources(
    env: str = Depends(current_environment), tenant: int | None = Depends(current_tenant),
) -> dict:
    """Every call source connected in this environment, newest first — the 'existing
    agents' list."""
    return {"call_sources": [
        {**_public(r), "agent_name": r["agent_name"], "call_log_only": r["agent_kind"] == CALL_LOG_KIND}
        for r in list_call_sources(env) if owned(r, tenant)
    ], "environment": env}


@router.post("/call-sources/agents")
async def create_agent_with_source(
    body: NewCallAgent, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    """Add a new agent and connect its call log in one step.

    The connection (with the confirmed mapping) and the flow are checked BEFORE anything
    is saved, so a wrong URL, token or mapping never leaves an orphan agent behind. The
    agent is kind=call_log: no endpoint and no customer link, so it stays out of the
    crash-test pickers.

    The call source, docs and flow belong to this environment. A call-log agent of the
    same name that has no call source in this environment yet is reused (so Maya's dev and
    QA call logs are one agent); one that already has a source here is a conflict.
    """
    name = " ".join(body.agent_name.split())
    if not name:
        raise HTTPException(status_code=400, detail="give the agent a name")
    existing = get_agent_by_name_and_kind(name, CALL_LOG_KIND)
    if existing and not owned(existing, tenant):
        existing = None  # another tenant's agent of the same name: this one is new
    if existing and get_call_source_for_agent(existing["id"], env):
        raise HTTPException(
            status_code=409,
            detail=f"an agent named '{name}' already exists in {env} — open it from Existing agents' calls",
        )
    if body.modality not in ("chat", "voice"):
        raise HTTPException(status_code=400, detail="modality must be chat or voice")
    docs = [d for d in body.docs if d.text.strip()]
    if len(docs) + (1 if body.flow else 0) > 2:
        raise HTTPException(status_code=400, detail="upload at most 2 files (docs and flow together)")
    try:
        conn = _clean_connection(body.source)
        if not conn["token"]:
            raise CallSourceError("a token is required", 400)
        await _check_source(conn, body.source.mapping)
    except CallSourceError as e:
        raise _http(e) from e
    # The flow must be readable too — checked before anything is saved.
    parsed_flow = (
        await parse_uploaded_flow(body.flow.text, body.flow.name) if body.flow else None
    )

    if existing:
        agent_id = existing["id"]
        if get_agent_environment(agent_id, env) is None:
            set_agent_environment(agent_id, env, {
                "endpoint_url": "", "response_path": "reply",
                "request_template": DEFAULT_REQUEST_TEMPLATE,
            })
    else:
        agent_id = insert_agent(
            name=name,
            kind=CALL_LOG_KIND,
            endpoint_url="",
            response_path="reply",
            request_template=DEFAULT_REQUEST_TEMPLATE,
            description=body.description.strip() or None,
            modality=body.modality,
            environment=env,
            tenant_id=tenant,
        )
    row = upsert_call_source(
        agent_id, body.source.name.strip() or conn["host"], conn["base_url"], conn["token"],
        conn["list_path"], conn["call_path"], body.source.mapping, conn["headers"],
        environment=env,
    )
    if docs:
        text = "\n\n".join(f"### {d.name}\n{d.text.strip()}" for d in docs)
        set_agent_knowledge(agent_id, text[:AGENT_KNOWLEDGE_MAX_CHARS], ", ".join(d.name for d in docs), env)
    flow_name = None
    if parsed_flow:
        flow_name = body.flow.name or parsed_flow["agent_name"]
        insert_agent_flow(
            agent_id=agent_id, name=flow_name, source_format=parsed_flow["source_format"],
            raw_source=body.flow.text, nodes=parsed_flow["nodes"], edges=parsed_flow["edges"],
            extraction_method=parsed_flow["extraction_method"], environment=env,
        )
    return {
        "agent_id": agent_id,
        "environment": env,
        "call_source": _public(row),
        "docs": [d.name for d in docs],
        "flow": {"name": flow_name, "steps": len(parsed_flow["nodes"])} if parsed_flow else None,
    }


@router.get("/agents/{agent_id}/call-source")
def get_source(agent_id: int, env: str = Depends(current_environment)) -> dict:
    _agent_or_404(agent_id)
    return {"call_source": _public(get_call_source_for_agent(agent_id, env)), "environment": env}


@router.put("/agents/{agent_id}/call-source")
async def save_source(
    agent_id: int, body: CallSourceIn, env: str = Depends(current_environment),
) -> dict:
    """Save the connection + confirmed mapping — only after reading the list with it works.
    It is this environment's call source (e.g. Maya QA's call log)."""
    _agent_or_404(agent_id)
    try:
        conn = _clean_connection(body, *_saved(agent_id, env))
        if not conn["token"]:
            raise CallSourceError("a token is required", 400)
        await _check_source(conn, body.mapping)
    except CallSourceError as e:
        raise _http(e) from e
    row = upsert_call_source(
        agent_id, body.name.strip() or conn["host"], conn["base_url"], conn["new_token"],
        conn["list_path"], conn["call_path"], body.mapping, conn["headers"],
        environment=env,
    )
    return {"call_source": _public(row)}


@router.delete("/agents/{agent_id}/call-source")
def remove_source(agent_id: int, env: str = Depends(current_environment)) -> dict:
    _agent_or_404(agent_id)
    return {"deleted": delete_call_source(agent_id, env), "environment": env}


@router.post("/agents/{agent_id}/call-source/test")
async def test_source(
    agent_id: int, body: CallSourceIn, env: str = Depends(current_environment),
) -> dict:
    """Try these connection details + mapping (saved token as fallback) without saving."""
    _agent_or_404(agent_id)
    try:
        conn = _clean_connection(body, *_saved(agent_id, env))
        if not conn["token"]:
            raise CallSourceError("a token is required", 400)
        seen = await _check_source(conn, body.mapping)
    except CallSourceError as e:
        raise _http(e) from e
    return {"ok": True, "calls_seen": seen}


@router.get("/agents/{agent_id}/call-source/calls")
async def list_source_calls(
    agent_id: int, limit: int = CALL_SOURCE_LIST_LIMIT, env: str = Depends(current_environment),
) -> dict:
    _agent_or_404(agent_id)
    source = get_call_source_for_agent(agent_id, env)
    if source is None:
        raise HTTPException(status_code=404, detail=f"this agent has no call source in {env} yet")
    limit = max(1, min(limit, 200))
    try:
        calls = await json_api.list_calls(source_from_row(source), limit)
    except CallSourceError as e:
        raise _http(e) from e
    # Mark calls already analysed for this agent: how often, the latest verdict, and the
    # run whose saved report holds it (opened from the list without judging again).
    history = imported_call_history(agent_id, [c["id"] for c in calls], env)
    for c in calls:
        h = history.get(c["id"]) or {}
        c["times_analysed"] = h.get("times_analysed") or 0
        c["last_verdict"] = h.get("last_verdict")
        c["last_severity"] = h.get("last_severity")
        c["last_run_id"] = h.get("last_run_id")
    return {"calls": calls, "environment": env}


@router.post("/imports")
async def import_and_analyse(
    body: ImportCalls, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    agent = _agent_or_404(body.agent_id, tenant)
    source = get_call_source_for_agent(body.agent_id, env)
    if source is None:
        raise HTTPException(
            status_code=400, detail=f"connect a call source for this agent in {env} first"
        )

    call_ids = list(dict.fromkeys(c.strip() for c in body.call_ids if c and c.strip()))
    if not call_ids:
        raise HTTPException(status_code=400, detail="pick at least one call")
    bad = [c for c in call_ids if not valid_call_id(c)]
    if bad:
        raise HTTPException(status_code=400, detail=f"not a valid call id: {bad[0][:40]}")
    if len(call_ids) > CALL_IMPORT_MAX_CALLS:
        raise HTTPException(
            status_code=400,
            detail=f"at most {CALL_IMPORT_MAX_CALLS} calls per import (got {len(call_ids)})",
        )

    try:
        run_id = await import_calls(source_from_row(source), agent, call_ids)
    except CallSourceError as e:
        raise _http(e) from e
    except RedactionUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    try:
        client = await get_client()
        await client.start_workflow(
            CallAnalysisWorkflow.run,
            CallAnalysisInput(run_id=run_id, work_share=WORK_CONCURRENCY),
            id=f"agentshield-analysis-{run_id}",
            task_queue=TEMPORAL_TASK_QUEUE,
        )
    except Exception as e:
        update_run(run_id, status="error", finished=True)
        raise HTTPException(
            status_code=503,
            detail=(
                "the calls were imported, but the Temporal server could not be reached so "
                f"they were not analysed ({type(e).__name__}). Start it with: "
                "temporal server start-dev"
            ),
        ) from e
    return {"run_id": run_id, "calls": len(call_ids), "environment": env}
