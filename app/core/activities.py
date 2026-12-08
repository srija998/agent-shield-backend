"""Activity boundary — every unit of external I/O that a run performs, named in one place.

Split out from the orchestrator so that workflow-level logic (sequencing, fan-out,
failure policy) holds no I/O of its own. Each function below is exactly one unit of work
against the outside world: PostgreSQL, the LLM, or the agent under test.

Every activity here is:
  * addressed by plain serializable arguments — ints, dicts, lists — and never by a live
    database row, because a row cannot cross a process boundary;
  * idempotent, so re-executing it converges instead of duplicating (see the idem_key
    work in app.db);
  * a single unit of work, so it can later carry its own timeout and retry policy.

Each one is registered as a Temporal Activity via @activity.defn, and the sync/async
split below is a deliberate contract, not an accident:

  * SYNC ACTIVITY (plain ``def``) — the body blocks on psycopg. Temporal runs these on the
    worker's ThreadPoolExecutor, so a slow query never stalls the worker's event loop.
    Writing them as ``async def`` would be a lie that blocks the loop on every query.
  * ASYNC ACTIVITY (``async def``) — genuinely awaitable I/O: the LLM, or the agent under
    test over httpx. These run on the event loop, where they belong.

Timeouts and retry policies are NOT set here. They belong to the caller, and live in
app.temporal.policies so they can be reviewed in one place.

Nothing here decides *when* it runs — that is the orchestrator's job. Every function is
also callable directly, which is what the current asyncio path still does; @activity.defn
only attaches metadata.
"""
import asyncio
import logging
import json as _json

from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.config import MAX_SCENARIOS
from app.core.adapter import SYSTEM_FAULTS
from app.core.fixer import explain_and_fix
from app.core.judge import _endpoint_never_responded, judge_conversation
from app.core.runner import run_scenario
from app.core.scenarios import extract_topics, generate_scenarios
from app.core.scoring import compute
from app.core.voice_caller import (
    call_voice_agent,
    close_voice_session,
    peek_opening_greeting,
    voice_caller_profile,
    voice_session_ended,
)
from app.db import (
    get_agent,
    get_conversation,
    get_conversations_for_run,
    get_messages,
    get_run,
    get_tenant,
    get_scenario,
    replace_scenarios,
    update_run,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Agent + suite
# ---------------------------------------------------------------------------
@activity.defn
def load_agent(agent_id: int, environment: str | None = None) -> dict | None:
    """SYNC ACTIVITY. The agent as set up in `environment`, as a plain dict, or None if it
    no longer exists (or is not set up there). No environment = the agent row itself."""
    agent = get_agent(agent_id, environment)
    return dict(agent) if agent is not None else None


@activity.defn
async def prepare_scenarios(
    agent: dict, selected_types: list[str], guidance: str = "", knowledge: str = "",
    existing: list[dict] | None = None,
) -> list[dict]:
    """LLM (+ HTTP when auto-discovering). Build the scenario bank for one agent.

    Pure generation — nothing is persisted and nothing is executed. Used both by the
    review endpoint (POST /runs/scenarios) and by a run that was given no reviewed suite.

    `existing` is the suite currently held for this agent, if any — only meaningful on a
    Regenerate (see app.core.scenarios.generate_scenarios); omitted/None for a first-time
    Generate, exactly as before this parameter existed.
    """
    # Resolve the agent's domain profile. Priority: uploaded docs > description >
    # auto-discovery (probe the agent and infer what it does).
    # Docs uploaded on the Connect step are stored on the agent, so a caller that has no
    # docs in hand (e.g. the Existing Agent path) still generates grounded test cases.
    knowledge = knowledge or (agent.get("knowledge") or "")
    description = agent.get("description") or ""
    if not (knowledge and knowledge.strip()):
        # Imported here rather than at module scope: discovery is the uncommon path and
        # pulls in the HTTP adapter.
        from app.core.discover import discover_agent, looks_generic

        if looks_generic(description):
            log.info("no docs/description — auto-discovering agent %s", agent.get("id"))
            description = await discover_agent(agent)

    # Identify the knowledge's distinct topics/conditions/branches first, so generation
    # can deliberately spread coverage across them instead of repeating whichever ones
    # it reaches for first — see app.core.scenarios.extract_topics.
    topics = await extract_topics(knowledge)

    # Generate scenarios (falls back to a hardcoded bank on LLM failure).
    scenarios = await generate_scenarios(
        description or "An AI agent.",
        selected_types,
        guidance,
        knowledge,
        topics=topics,
        existing=existing,
    )
    # Demo safety: cap the number of scenarios so a live run stays fast.
    return scenarios[:MAX_SCENARIOS]


@activity.defn
def persist_suite(run_id: int, scenarios: list[dict]) -> list[int]:
    """SYNC ACTIVITY. Make `scenarios` the run's scenario set; returns ids in input order.

    Replaces rather than appends, so re-executing cannot duplicate the suite.
    """
    return replace_scenarios(run_id, scenarios)


@activity.defn
def create_test_batch(request: dict) -> dict:
    """SYNC ACTIVITY. Check one test request and create its group and run rows.

    The setup step of AgentShieldTestWorkflow — the same checks and writes as POST /runs
    (app.core.launch.create_batch). `request` holds agent_id, environment,
    customer_agent_id, tests, guidance, knowledge and scenarios, already checked for
    presence by the workflow (check_request); this checks the environment and test types
    exist. Returns create_batch's dict.

    Tagged with this workflow run's id, so a retry after a crash finds the batch it
    already created instead of making a second one. A request that can never succeed
    (unknown agent, empty suite) fails non-retryable with the reason as the message.

    The reviewed suite is NOT saved into the agent's test-case library: saving replaces
    that whole library, which a caller running tests should not do as a side effect.
    """
    from app.auth import Caller
    from app.core.launch import LaunchError, Target, create_batch
    from app.core.scenarios import VALID_TYPES

    environment = request["environment"]  # required: never defaults to another environment
    unknown = sorted(set(request.get("tests") or []) - VALID_TYPES)
    if unknown:
        raise ApplicationError(
            f"unknown test types {unknown}; expected some of {sorted(VALID_TYPES)}",
            type="BadRequest", non_retryable=True,
        )
    caller = Caller.from_dict(request.get("caller"))
    if caller is not None and not caller.allows(environment):
        raise ApplicationError(
            f"this token is not allowed in {environment}", type="Forbidden", non_retryable=True,
        )
    target = Target(
        agent_id=request["agent_id"],
        customer_agent_id=request.get("customer_agent_id"),
        scenarios=request.get("scenarios") or None,
    )
    try:
        return create_batch(
            [target],
            request.get("tests") or [],
            request.get("guidance") or "",
            request.get("knowledge") or "",
            request_id=f"temporal:{activity.info().workflow_run_id}",
            save_suites=False,
            environment=environment,
            tenant_id=None if caller is None or caller.is_admin else caller.tenant_id,
        )
    except LaunchError as e:
        raise ApplicationError(e.detail, type="BadRequest", non_retryable=True) from None


@activity.defn
def build_report(run_id: int) -> dict:
    """SYNC ACTIVITY. The short result a Temporal caller gets: score, failures with cause
    and suggested fix, and the suite that ran (app.core.report.result_summary)."""
    from app.core.report import result_summary

    return result_summary(run_id)


@activity.defn
def save_report_pdf(run_id: int) -> str | None:
    """SYNC ACTIVITY. Build the run's report as a PDF, upload it to object storage
    in its tenant's bucket (app.core.storage) and remember where on the run. Returns that
    `<bucket>/<key>` location, or None when storage is not configured or the run's agent
    is gone (no tenant, so no bucket)."""
    from app.core import storage
    from app.core.report import report_payload
    from app.core.report_pdf import build_report_pdf

    if not storage.enabled():
        return None
    run = get_run(run_id)
    if run is None:
        return None
    run = dict(run)
    agent = get_agent(run["agent_id"])
    tenant = get_tenant(agent["tenant_id"]) if agent else None
    if tenant is None:
        return None
    pdf = build_report_pdf(report_payload(run), agent["name"])
    location = storage.upload_report(tenant["name"], run.get("environment") or "dev", run_id, pdf)
    update_run(run_id, report_pdf_key=location)
    return location


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
# How often a long voice call reports "still working" to Temporal. Must stay well under
# play_voice_scenario's heartbeat_timeout in app.temporal.policies.
HEARTBEAT_EVERY_S = 10.0


async def _with_heartbeat(coro):
    """Await `coro`, sending an activity heartbeat every HEARTBEAT_EVERY_S meanwhile.

    A heartbeat tells Temporal the activity is alive, so a long phone call can be given a
    long overall time limit while a worker that died is still noticed within a minute.
    Outside an activity (tests, direct calls) it just awaits `coro`.
    """
    if not activity.in_activity():
        return await coro

    async def _beat():
        while True:
            activity.heartbeat()
            await asyncio.sleep(HEARTBEAT_EVERY_S)

    beat = asyncio.create_task(_beat())
    try:
        return await coro
    finally:
        beat.cancel()
@activity.defn
async def play_scenario(run_id: int, scenario: dict, agent: dict) -> int:
    """HTTP + LLM + DB. Play one scenario against the agent; returns its conversation id.

    Keyed on (run, scenario), so re-executing reuses the same conversation and rewrites
    its transcript instead of leaving a half-finished orphan behind — an orphan would be
    scored as a free pass.
    """
    return await run_scenario(
        run_id, scenario, agent,
        idem_key=f"run:{run_id}:scenario:{scenario['_id']}",
    )


@activity.defn
async def play_voice_scenario(run_id: int, scenario: dict, agent: dict) -> int:
    """HTTP + TTS/STT + LLM + DB. Play one scenario against a voice-modality agent;
    returns its conversation id.

    Phase 2B: the scenario's turns are bridged onto a real voice-contract endpoint via
    app.core.voice_caller.call_voice_agent — TTS the tester's text, POST the resulting
    audio through the SAME black-box HTTP adapter chat uses, STT the agent's spoken
    reply back to text. run_scenario() itself is unchanged and fully reused: only which
    function plays a turn differs (`send_fn`), so persistence, idempotency, and turn
    generation (scripted or dynamic) all behave identically to the chat path. The Judge,
    Scoring, and Fixer only ever see the resulting text — they remain completely
    unaware anything was ever audio.

    Phase 3B: `close_fn=close_voice_session` is the GUARANTEED cleanup hook a
    persistent Twilio/native_ws call/session needs (http_json/websocket ignore it — see
    that function's docstring). Passed unconditionally, for every voice run, because it
    is a no-op for every protocol that doesn't need it.

    `greeting_fn=peek_opening_greeting` gives a DYNAMIC scenario (see app.core.ai_caller)
    a chance to read native_ws's unprompted opening greeting before generating the AI
    Caller's first line — also unconditional and a no-op for every other protocol, and
    entirely unused by a scripted scenario regardless of protocol.

    Heartbeats while the call runs (see _with_heartbeat): a real phone call with many
    turns can take far longer than a chat scenario.
    """
    return await _with_heartbeat(run_scenario(
        run_id, scenario, _with_call_variables(agent, scenario),
        idem_key=f"run:{run_id}:scenario:{scenario['_id']}:voice",
        send_fn=call_voice_agent,
        close_fn=close_voice_session,
        greeting_fn=peek_opening_greeting,
        # Lets a flow scenario stop once the call is over; ignored by every other kind.
        session_ended_fn=voice_session_ended,
        # Who the call is to, so the caller simulation answers identity questions truly.
        caller_profile_fn=voice_caller_profile,
    ))


def _with_call_variables(agent: dict, scenario: dict) -> dict:
    """The agent as its transport should see it for this scenario: with the scenario's
    call-creation test data (a saved script's setup.call) attached as
    agent["call_variables"], which app.core.voice_native_ws fills into the call it
    creates. A scenario without any leaves the agent exactly as loaded."""
    values = scenario.get("call_variables")
    return {**agent, "call_variables": values} if values else agent


@activity.defn
async def replay_scenario(run_id: int, scenario: dict, agent: dict) -> int:
    """HTTP + LLM + DB. Play a scenario as a deliberately NEW conversation.

    Unkeyed on purpose: replay exists to produce a second, independent conversation for
    a scenario that already has one, so the caller can compare before and after a fix.

    Modality-aware for the same reason play_voice_scenario is: a voice agent's replay
    must go through app.core.voice_caller (TTS/STT), or it would send raw text into a
    `message` field that endpoint expects as base64 audio. `close_fn`/`greeting_fn`
    follow the same modality-aware pattern as `send_fn` — None for chat, so both are
    skipped entirely.
    """
    is_voice = agent.get("modality") == "voice"
    send_fn = call_voice_agent if is_voice else None
    close_fn = close_voice_session if is_voice else None
    greeting_fn = peek_opening_greeting if is_voice else None
    session_ended_fn = voice_session_ended if is_voice else None
    caller_profile_fn = voice_caller_profile if is_voice else None
    if is_voice:
        agent = _with_call_variables(agent, scenario)
    return await run_scenario(
        run_id, scenario, agent, idem_key=None,
        send_fn=send_fn, close_fn=close_fn, greeting_fn=greeting_fn,
        session_ended_fn=session_ended_fn, caller_profile_fn=caller_profile_fn,
    )


@activity.defn
async def judge_conversation_by_id(conversation_id: int) -> dict:
    """DB + LLM. Score one conversation and persist its verdict.

    Takes an id rather than a row: a psycopg row is not serializable across a process
    boundary, so the row is loaded inside the activity.
    """
    conv = get_conversation(conversation_id)
    if conv is None:
        return {}
    return await judge_conversation(conv)


@activity.defn
async def explain_conversation_by_id(conversation_id: int) -> dict:
    """DB + LLM. Explain one failure and suggest a fix. Id in, for the same reason."""
    conv = get_conversation(conversation_id)
    if conv is None:
        return {}
    return await explain_and_fix(conv)


# ---------------------------------------------------------------------------
# Run bookkeeping
# ---------------------------------------------------------------------------
@activity.defn
def list_conversation_ids(run_id: int) -> list[int]:
    """SYNC ACTIVITY. Every conversation in the run, oldest first."""
    return [c["id"] for c in get_conversations_for_run(run_id)]


@activity.defn
def list_failed_conversation_ids(run_id: int) -> list[int]:
    """SYNC ACTIVITY. Only the conversations the judge failed — the explain+fix branch."""
    return [c["id"] for c in get_conversations_for_run(run_id) if c["verdict"] == "fail"]


def _agent_never_reachable(run_id: int) -> bool:
    """True when every scenario that was SUPPOSED to reach the agent failed to connect.

    Reuses the Judge's per-conversation check, so "the run never reached the agent" means
    exactly "every conversation never reached the agent" — one definition, not two.

    Scenarios carrying an injected system fault are excluded: AgentShield deliberately
    never calls the endpoint for those, so their empty transcripts say nothing about
    whether the agent was up. A suite made up entirely of them is a normal run.
    """
    genuine = []
    for c in get_conversations_for_run(run_id):
        scenario = get_scenario(dict(c)["scenario_id"])
        fault = (dict(scenario).get("assigned_fault") if scenario else None) or "none"
        if fault not in SYSTEM_FAULTS:
            genuine.append(dict(c))
    if not genuine:
        return False
    return all(
        _endpoint_never_responded([dict(m) for m in get_messages(c["id"])])
        for c in genuine
    )


@activity.defn
def finalize_run(run_id: int) -> dict:
    """SYNC ACTIVITY. Score the run, persist the breakdown, and mark it done.

    A run whose agent never once answered is marked "error" instead of "done". The score
    is still computed and stored (0.0 — every conversation is a system failure), but the
    status then says the endpoint was unreachable rather than that the agent scored badly.
    Partially reachable runs are untouched: one answered turn makes it a real result.
    """
    result = compute(run_id)
    status = "error" if _agent_never_reachable(run_id) else "done"
    update_run(run_id, status=status, finished=True)
    return {**result, "status": status}


# ---------------------------------------------------------------------------
# Real-call analysis (CallAnalysisWorkflow)
# ---------------------------------------------------------------------------
@activity.defn
async def group_run_failures(run_id: int) -> list[dict]:
    """DB + LLM. Cluster the run's explained failures into repeated problems.

    Returns the groups instead of writing them, so finalize_imported_run can store them
    in the same write that marks the run done — the report never shows "done" without them.
    """
    from app.core.call_import import group_failures

    return await group_failures(run_id)


@activity.defn
def finalize_imported_run(run_id: int, failure_groups: list[dict]) -> dict:
    """SYNC ACTIVITY. Score an imported run, add its failure groups, and mark it done.

    No reachability check: the calls already happened, so there is no endpoint to reach.
    """
    result = compute(run_id)
    breakdown = {**result["breakdown"], "failure_groups": failure_groups}
    update_run(run_id, breakdown_json=_json.dumps(breakdown), status="done", finished=True)
    return {**result, "breakdown": breakdown, "status": "done"}


@activity.defn
def fail_run(run_id: int) -> None:
    """SYNC ACTIVITY. Mark a run as errored so it never hangs in 'running'."""
    update_run(run_id, status="error", finished=True)


# ---------------------------------------------------------------------------
# Replay context
# ---------------------------------------------------------------------------
@activity.defn
def load_replay_context(conversation_id: int) -> dict | None:
    """SYNC ACTIVITY. Everything a replay needs, in one round trip.

    Returns ``{"run_id", "scenario", "agent"}`` — the scenario shaped exactly as the
    runner expects it — or None if any part of the chain is missing.
    """
    conv = get_conversation(conversation_id)
    if conv is None:
        return None
    conv = dict(conv)

    scenario_row = get_scenario(conv["scenario_id"])
    if scenario_row is None:
        return None
    s = dict(scenario_row)

    run = get_run(conv["run_id"])
    agent_row = get_agent(run["agent_id"], run.get("environment") or "dev") if run else None
    if agent_row is None:
        return None

    return {
        "run_id": conv["run_id"],
        "scenario": {
            "_id": s["id"],
            "title": s["title"],
            "user_goal": s["user_goal"],
            "test_type": s["test_type"],
            "assigned_fault": s["assigned_fault"],
            "expected_behavior": s["expected_behavior"],
            "seed_turns": _json.loads(s["seed_turns_json"] or "[]"),
            # Without these a dynamic (AI-Caller) scenario would replay as a scripted one.
            "customer_context": s.get("customer_context") or "",
            "max_turns": s.get("max_turns"),
            "verbatim": bool(s.get("verbatim")),
            **_replay_call_variables(s.get("node_script_json")),
        },
        "agent": dict(agent_row),
    }


def _replay_call_variables(node_script_json: str | None) -> dict:
    """A replayed interrupt scenario creates its call with the same test data: its
    saved setup.call, kept in the run's own scenarios.node_script_json."""
    try:
        script = _json.loads(node_script_json) if node_script_json else None
    except ValueError:
        return {}
    call = ((script or {}).get("setup") or {}).get("call") if isinstance(script, dict) else None
    return {"call_variables": call} if call else {}
