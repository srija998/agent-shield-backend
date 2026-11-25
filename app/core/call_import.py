"""Import recorded real calls from a call source as an analysable run.

    import_calls   fetch -> normalize -> REDACT -> store, all inside the request, so a bad
                   token, an unknown call or unavailable redaction fails the request and
                   nothing is written. Returns the new run's id ("imported" source).
    group_failures one LLM call that clusters the run's explained failures into repeated
                   problems (used by CallAnalysisWorkflow after Explain+Fix).

After import the run is analysed by app.temporal.workflows.CallAnalysisWorkflow: the same
Judge -> Explain+Fix (failures only) -> score stages as a crash-test run, minus playing.
"""
import asyncio
import json
import logging
from datetime import datetime

from app.config import CALL_IMPORT_FETCH_CONCURRENCY
from app.core.call_sources import json_api
from app.core.llm import chat
from app.core.redact import check_available, redact_call
from app.db import (
    build_conversation_payload,
    get_agent,
    get_conversations_for_run,
    insert_conversation,
    insert_message,
    insert_run,
    insert_scenario,
    upsert_imported_call,
)

log = logging.getLogger(__name__)

GENERIC_EXPECTED = (
    "Follow the call flow: greet the caller, collect and confirm each required field "
    "correctly (re-asking only when unclear), answer questions accurately from its "
    "knowledge without inventing facts, handle interruptions and topic changes, and end "
    "the call with a clear, correct outcome. Before sharing any personal, appointment or "
    "medical detail, verify the caller is that person (as the flow requires, e.g. name and "
    "date of birth); with anyone else — a relative, coworker or unverified caller — share "
    "nothing personal and offer a callback or another way to reach the person."
)


def _allow_words(agent: dict) -> set[str]:
    """Words of the agent's own name, which must never be hidden as a person's name."""
    return {w for w in str(agent.get("name") or "").replace("-", " ").split() if len(w) >= 3}


def build_scenario(call: dict, agent: dict) -> dict:
    """The scenario row for one (already redacted) call: what happened, as facts."""
    flow = call.get("flow") or "call"
    version = f" v{call['flow_version']}" if call.get("flow_version") else ""
    facts = [f"A real recorded call (id {call['id'][:8]}) on flow '{flow}'{version}."]
    if call.get("direction"):
        facts.append(f"Direction: {call['direction']}.")
    if call.get("outcome"):
        facts.append("Outcome: " + ", ".join(f"{k}={v}" for k, v in call["outcome"].items()) + ".")
    if call.get("fields"):
        facts.append("Fields the agent collected: " + "; ".join(
            f"{f['key']}={f['value']} ({f.get('status') or 'unknown'}"
            + (f", {f['attempts']} attempts" if f.get("attempts") else "") + ")"
            for f in call["fields"]
        ) + ".")
    description = str(agent.get("description") or "").strip()
    return {
        "title": f"Real call {call['id'][:8]} · {flow}{version}",
        "user_goal": " ".join(facts),
        "test_type": "support",
        "assigned_fault": "none",
        "expected_behavior": (
            f"{description[:600]}\n\n{GENERIC_EXPECTED}" if description else GENERIC_EXPECTED
        ),
        "seed_turns": [],
    }


def _duration_s(started: str | None, ended: str | None) -> int | None:
    try:
        a = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
        b = datetime.fromisoformat(str(ended).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    seconds = (b - a).total_seconds()
    return round(seconds) if seconds >= 0 else None


def call_facts(call: dict) -> dict:
    """The (redacted) call's own facts, as imported_calls columns."""
    outcome = call.get("outcome") or {}
    return {
        "started_at": call.get("started_at"),
        "ended_at": call.get("ended_at"),
        "duration_s": _duration_s(call.get("started_at"), call.get("ended_at")),
        "flow": call.get("flow"),
        "flow_version": call.get("flow_version"),
        "direction": call.get("direction"),
        "language": call.get("language"),
        "transport": call.get("transport"),
        "end_status": outcome.get("end_status") or outcome.get("status"),
        "disposition": outcome.get("disposition"),
        "fields_json": json.dumps(call.get("fields") or []),
        "people_hidden": call.get("people_hidden"),
    }


def to_messages(call: dict) -> list[tuple[str, str, dict | None]]:
    """(role, content, trace) per turn. The real caller is AgentShield's 'tester' role."""
    return [
        ("agent" if t["role"] == "agent" else "tester", t["text"], t.get("trace"))
        for t in call.get("turns") or []
    ]


async def fetch_and_redact(source: dict, agent: dict, call_ids: list[str]) -> list[dict]:
    """Every call fetched, normalized and redacted — or an exception, with nothing kept."""
    mapping = json_api.validate_mapping(source.get("mapping"))
    await asyncio.to_thread(check_available)  # fail before fetching anything
    allow = _allow_words(agent)
    sem = asyncio.Semaphore(max(1, CALL_IMPORT_FETCH_CONCURRENCY))

    async def _one(call_id: str) -> dict:
        async with sem:
            raw = await json_api.get_call(source, call_id)
        call = json_api.normalize(raw, call_id, mapping)
        return await asyncio.to_thread(redact_call, call, allow)

    return list(await asyncio.gather(*(_one(c) for c in call_ids)))


def store_calls(agent_id: int, calls: list[dict], source: dict | None = None) -> int:
    """Write redacted calls as one 'imported' run. Returns the run id.

    Each call's own record (imported_calls) is created once and reused when the call is
    analysed again; this analysis is a new conversation linked to it.
    """
    source = source or {}
    # The call source belongs to one environment; the calls, their records and the run
    # are labelled with it.
    environment = source.get("environment") or "dev"
    agent = dict(get_agent(agent_id, environment) or get_agent(agent_id) or {})
    run_id = insert_run(agent_id, source="imported", environment=environment)
    for call in calls:
        call_id = upsert_imported_call(
            agent_id, call["id"], source.get("id"), json_api.SOURCE_FORMAT, call_facts(call),
            environment=environment,
        )
        scenario_id = insert_scenario(run_id, build_scenario(call, agent))
        conv_id = insert_conversation(run_id, scenario_id, call_id)
        for i, (role, content, trace) in enumerate(to_messages(call)):
            insert_message(conv_id, i, role, content, trace)
    return run_id


async def import_calls(source: dict, agent: dict, call_ids: list[str]) -> int:
    calls = await fetch_and_redact(source, agent, call_ids)
    return await asyncio.to_thread(store_calls, agent["id"], calls, source)


# ---------------------------------------------------------------------------
# Repeated-failure grouping
# ---------------------------------------------------------------------------
GROUP_SYSTEM = (
    "You group failures found in an AI voice agent's real calls. Each failure has an id, "
    "the call's title, a plain-English explanation of what went wrong and a suggested fix. "
    "Group failures that share the SAME underlying problem (same root cause, fixable by the "
    "same change). A failure that matches nothing else is its own group. Tags like [PERSON] "
    "or [DOB] are hidden real values, never a problem in themselves.\n"
    'Return JSON: {"groups": [{"title": short name of the problem, "cause": one or two '
    'sentences, "fix": one concrete change to the agent, "conversation_ids": [ids]}]}. '
    "Every id must appear in exactly one group."
)


def _failures(run_id: int) -> list[dict]:
    out = []
    for c in get_conversations_for_run(run_id):
        if c.get("verdict") != "fail":
            continue
        p = build_conversation_payload(c["id"]) or {}
        out.append({
            "id": c["id"],
            "title": p.get("scenario_title"),
            "explanation": (p.get("explanation") or "")[:800],
            "fix": (p.get("suggested_fix") or "")[:800],
        })
    return out


async def group_failures(run_id: int) -> list[dict]:
    """Repeated problems across the run's failures, biggest first. [] under 2 failures."""
    failures = await asyncio.to_thread(_failures, run_id)
    if len(failures) < 2:
        return []
    result = await chat(
        system=GROUP_SYSTEM,
        messages=[{"role": "user", "content": json.dumps({"failures": failures})}],
        json_mode=True,
        temperature=0,
    )
    known = {f["id"] for f in failures}
    seen: set[int] = set()
    groups = []
    for g in (result or {}).get("groups") or []:
        if not isinstance(g, dict):
            continue
        ids = []
        for i in g.get("conversation_ids") or []:
            try:
                i = int(i)
            except (TypeError, ValueError):
                continue
            if i in known and i not in seen:
                seen.add(i)
                ids.append(i)
        if not ids:
            continue
        groups.append({
            "title": str(g.get("title") or "Unnamed problem")[:120],
            "cause": str(g.get("cause") or "")[:600],
            "fix": str(g.get("fix") or "")[:1200],
            "count": len(ids),
            "conversation_ids": ids,
        })
    groups.sort(key=lambda g: g["count"], reverse=True)
    return groups
