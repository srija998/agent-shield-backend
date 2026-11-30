"""PostgreSQL helpers. Raw SQL through psycopg — no ORM.

The schema itself is owned by Alembic migrations (`migrations/versions/`); apply them with
`alembic upgrade head`. To change the schema, add a new migration (`alembic revision -m
"..."`) — never edit tables from here. Rows come back as plain dicts (psycopg `dict_row`),
so callers use row["col"].
"""
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row

from app.config import DATABASE_URL, DB_SCHEMA


# Customer names for agents connected through "Connect Your AI Agent". There is no login
# yet, so each newly connected agent gets its own generated "New Customer N" placeholder,
# to be replaced by the real customer identity once auth exists.
NEW_CUSTOMER_PREFIX = "New Customer"


def get_conn() -> psycopg.Connection:
    """Return a connection whose rows are dicts (access by column name).

    search_path is pinned to DB_SCHEMA, so every unqualified table name in this module
    resolves to the app's schema (default "public")."""
    return psycopg.connect(
        DATABASE_URL, row_factory=dict_row, options=f"-c search_path={DB_SCHEMA}"
    )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Small query helpers (no ORM). Rows come back as dicts.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Environments of the agent under test (dev / qa / uat ...). The settings below live in
# agent_environments, one row per agent per environment. The same columns on `agents`
# mirror the 'dev' row (kept so a downgrade of migration 0007 loses nothing).
# ---------------------------------------------------------------------------
ENV_SETTINGS = (
    "endpoint_url", "auth_header", "request_template", "response_path", "http_method",
    "query_param_map", "voice_protocol", "protocol_config", "knowledge", "knowledge_name",
    "system_prompt",
)
# NOT NULL columns of agent_environments, and the value a new row gets when none is given.
_ENV_DEFAULTS = {"http_method": "POST", "voice_protocol": "http_json"}
# None for these means "keep what is stored" (same rule as update_agent_connection).
_ENV_KEEP_IF_NONE = ("protocol_config", "system_prompt")
MIRROR_ENVIRONMENT = "dev"


def _overlay(agent: dict, env_row: dict | None, environment: str) -> dict:
    """The agent as seen in one environment: that environment's settings over the agent
    row. An environment that isn't set up has no settings (all None)."""
    a = dict(agent)
    for c in ENV_SETTINGS:
        a[c] = env_row[c] if env_row is not None else None
    a["environment"] = environment
    a["environment_configured"] = env_row is not None
    return a


def get_agent(agent_id: int, environment: str | None = None) -> dict | None:
    """The agent row. With `environment`: the agent as set up in that environment (its
    URL, auth, protocol, knowledge...), or None when it isn't set up there — callers that
    need to tell "no such agent" from "not set up here" use get_agent_environment."""
    conn = get_conn()
    row = conn.execute("SELECT * FROM agents WHERE id = %s", (agent_id,)).fetchone()
    if row is None or environment is None:
        conn.close()
        return row
    env_row = conn.execute(
        "SELECT * FROM agent_environments WHERE agent_id = %s AND environment = %s",
        (agent_id, environment),
    ).fetchone()
    conn.close()
    return _overlay(row, env_row, environment) if env_row is not None else None


def get_agent_environment(agent_id: int, environment: str) -> dict | None:
    """The agent_environments row for this agent + environment, or None."""
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM agent_environments WHERE agent_id = %s AND environment = %s",
        (agent_id, environment),
    ).fetchone()
    conn.close()
    return row


def list_agent_environments(agent_id: int) -> list[dict]:
    """Every environment this agent is set up in, oldest first."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM agent_environments WHERE agent_id = %s ORDER BY id", (agent_id,)
    ).fetchall()
    conn.close()
    return rows


def _upsert_env_row(conn, agent_id: int, environment: str, values: dict) -> None:
    """Create or update one agent_environments row with the given settings only.

    Settings not in `values` keep their stored value (or the column default on insert).
    None for protocol_config / system_prompt also keeps the stored value. When the
    environment is the mirrored one ('dev'), the same settings are written to `agents`.
    """
    values = {k: v for k, v in values.items() if k in ENV_SETTINGS}
    insert_vals = {**_ENV_DEFAULTS, **{k: v for k, v in values.items() if v is not None or k not in _ENV_DEFAULTS}}
    cols = list(insert_vals)
    now = now_iso()
    updates = [
        f"{c} = COALESCE(EXCLUDED.{c}, agent_environments.{c})" if c in _ENV_KEEP_IF_NONE or c in _ENV_DEFAULTS
        else f"{c} = EXCLUDED.{c}"
        for c in values
    ]
    updates.append("updated_at = EXCLUDED.updated_at")
    conn.execute(
        f"""INSERT INTO agent_environments
               (agent_id, environment, {", ".join(cols) + "," if cols else ""} created_at, updated_at)
            VALUES (%s, %s, {"%s, " * len(cols)}%s, %s)
            ON CONFLICT (agent_id, environment) DO UPDATE SET {", ".join(updates)}""",
        (agent_id, environment, *(insert_vals[c] for c in cols), now, now),
    )
    if environment == MIRROR_ENVIRONMENT and values:
        sets = ", ".join(
            f"{c} = COALESCE(%s, {c})" if c in _ENV_KEEP_IF_NONE or c in _ENV_DEFAULTS else f"{c} = %s"
            for c in values
        )
        conn.execute(f"UPDATE agents SET {sets} WHERE id = %s", (*values.values(), agent_id))


def set_agent_environment(agent_id: int, environment: str, settings: dict) -> dict:
    """Set up (or update) the agent in one environment. Returns the stored row."""
    conn = get_conn()
    _upsert_env_row(conn, agent_id, environment, settings)
    row = conn.execute(
        "SELECT * FROM agent_environments WHERE agent_id = %s AND environment = %s",
        (agent_id, environment),
    ).fetchone()
    conn.commit()
    conn.close()
    return row


def get_agent_by_kind(kind: str) -> dict | None:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM agents WHERE kind = %s ORDER BY id LIMIT 1", (kind,)
    ).fetchone()
    conn.close()
    return row


def list_agents(environment: str | None = None) -> list[dict]:
    """Every agent. With `environment`: each as seen in that environment, flagged with
    `environment_configured` (an agent not set up there has no settings)."""
    conn = get_conn()
    rows = conn.execute("SELECT * FROM agents ORDER BY id").fetchall()
    if environment is None:
        conn.close()
        return rows
    env_rows = {
        r["agent_id"]: r for r in conn.execute(
            "SELECT * FROM agent_environments WHERE environment = %s", (environment,)
        ).fetchall()
    }
    conn.close()
    return [_overlay(r, env_rows.get(r["id"]), environment) for r in rows]


def insert_agent(
    name: str,
    kind: str,
    endpoint_url: str,
    response_path: str,
    request_template: str,
    auth_header: str | None = None,
    description: str | None = None,
    modality: str = "chat",
    voice_protocol: str = "http_json",
    http_method: str = "POST",
    query_param_map: str | None = None,
    reports_flow_signals: bool | None = None,
    protocol_config: str | None = None,
    system_prompt: str | None = None,
    environment: str = MIRROR_ENVIRONMENT,
    tenant_id: int | None = None,
) -> int:
    """A new agent of `tenant_id` (None = DEFAULT_TENANT_ID), set up in `environment`
    with the given connection."""
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO agents
           (name, kind, endpoint_url, auth_header, request_template,
            response_path, description, created_at, modality, voice_protocol,
            http_method, query_param_map, reports_flow_signals, protocol_config,
            system_prompt, tenant_id)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (name, kind, endpoint_url, auth_header, request_template,
         response_path, description, now_iso(), modality, voice_protocol,
         http_method, query_param_map, reports_flow_signals, protocol_config,
         system_prompt, tenant_id or DEFAULT_TENANT_ID),
    )
    agent_id = cur.fetchone()["id"]
    _upsert_env_row(conn, agent_id, environment, {
        "endpoint_url": endpoint_url, "auth_header": auth_header,
        "request_template": request_template, "response_path": response_path,
        "http_method": http_method, "query_param_map": query_param_map,
        "voice_protocol": voice_protocol, "protocol_config": protocol_config,
        "system_prompt": system_prompt,
    })
    conn.commit()
    conn.close()
    return agent_id


def update_agent_connection(
    agent_id: int,
    auth_header: str | None,
    request_template: str,
    response_path: str,
    modality: str,
    voice_protocol: str,
    http_method: str,
    query_param_map: str | None,
    reports_flow_signals: bool | None = None,
    protocol_config: str | None = None,
    system_prompt: str | None = None,
    environment: str = MIRROR_ENVIRONMENT,
) -> None:
    """Refresh a re-registered agent's connection details in place (in `environment`;
    modality and reports_flow_signals belong to the agent itself).

    Re-registering the same name+endpoint (POST /agents) reuses the existing row so
    its customer context and stored test cases stay attached — but that means a
    corrected auth_header/protocol/create-call body typed on a SECOND attempt was
    previously discarded silently (only description ever got updated), so a wrong
    API key or protocol typed on attempt 1 stuck around forever no matter how many
    times the form was resubmitted. This makes every reconnect attempt authoritative.

    reports_flow_signals, protocol_config and system_prompt are the exception: None (not
    sent) keeps the stored value, so reconnecting never erases a declared setting.
    (protocol_config '{}' resets to the defaults.)
    """
    conn = get_conn()
    conn.execute(
        """UPDATE agents SET modality = %s,
           reports_flow_signals = COALESCE(%s, reports_flow_signals)
           WHERE id = %s""",
        (modality, reports_flow_signals, agent_id),
    )
    _upsert_env_row(conn, agent_id, environment, {
        "auth_header": auth_header, "request_template": request_template,
        "response_path": response_path, "voice_protocol": voice_protocol,
        "http_method": http_method, "query_param_map": query_param_map,
        "protocol_config": protocol_config, "system_prompt": system_prompt,
    })
    conn.commit()
    conn.close()


def update_agent_description(agent_id: int, description: str) -> None:
    conn = get_conn()
    conn.execute("UPDATE agents SET description = %s WHERE id = %s", (description, agent_id))
    conn.commit()
    conn.close()


def set_agent_knowledge(
    agent_id: int, knowledge: str, knowledge_name: str | None = None,
    environment: str = MIRROR_ENVIRONMENT,
) -> None:
    """Attach the uploaded docs to the agent in `environment`, so later runs there can
    ground themselves on them."""
    conn = get_conn()
    _upsert_env_row(conn, agent_id, environment,
                    {"knowledge": knowledge, "knowledge_name": knowledge_name})
    conn.commit()
    conn.close()


import json as _json


def insert_run_group(environment: str = MIRROR_ENVIRONMENT) -> int:
    """Create the batch that a set of same-click runs belong to."""
    conn = get_conn()
    cur = conn.execute(
        "INSERT INTO run_groups (created_at, environment) VALUES (%s, %s) RETURNING id",
        (now_iso(), environment),
    )
    gid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return gid


def insert_run(
    agent_id: int,
    group_id: int | None = None,
    customer_agent_id: int | None = None,
    source: str = "test",
    environment: str = MIRROR_ENVIRONMENT,
) -> int:
    """One run against one agent. `group_id` ties it to the batch it was launched with.

    `source` is "test" for a crash-test run and "imported" for recorded real calls pulled
    from a call source (app.core.call_import)."""
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO runs (agent_id, status, started_at, group_id, customer_agent_id, source,
                             environment)
           VALUES (%s, 'running', %s, %s, %s, %s, %s) RETURNING id""",
        (agent_id, now_iso(), group_id, customer_agent_id, source, environment),
    )
    run_id = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return run_id


def insert_run_batch(
    request_id: str, targets: list[tuple[int, int | None]],
    environment: str = MIRROR_ENVIRONMENT,
) -> tuple[int, list[int], bool]:
    """Create a batch and one run per (agent_id, customer_agent_id), all in ONE transaction,
    tagged with `request_id`. Returns (group_id, run_ids in target order, created).

    Safe to call again with the same request_id: the batch that call already made is
    returned with created=False, and nothing new is inserted. This is what lets a Temporal
    activity retry without duplicating runs. Because the group and its runs commit
    together, a crash part-way never leaves a group with only some of its runs.
    """
    conn = get_conn()
    try:
        row = conn.execute(
            """INSERT INTO run_groups (created_at, request_id, environment) VALUES (%s, %s, %s)
               ON CONFLICT (request_id) DO NOTHING RETURNING id""",
            (now_iso(), request_id, environment),
        ).fetchone()
        if row is None:
            gid = conn.execute(
                "SELECT id FROM run_groups WHERE request_id = %s", (request_id,)
            ).fetchone()["id"]
            run_ids = [r["id"] for r in conn.execute(
                "SELECT id FROM runs WHERE group_id = %s ORDER BY id", (gid,)
            ).fetchall()]
            conn.rollback()
            return gid, run_ids, False
        gid = row["id"]
        run_ids = []
        for agent_id, customer_agent_id in targets:
            run_ids.append(conn.execute(
                """INSERT INTO runs (agent_id, status, started_at, group_id, customer_agent_id,
                                     source, environment)
                   VALUES (%s, 'running', %s, %s, %s, 'test', %s) RETURNING id""",
                (agent_id, now_iso(), gid, customer_agent_id, environment),
            ).fetchone()["id"])
        conn.commit()
        return gid, run_ids, True
    finally:
        conn.close()


def get_scenarios_for_run(run_id: int) -> list[dict]:
    """The run's frozen scenario copies, in the order they were saved."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM scenarios WHERE run_id = %s ORDER BY id", (run_id,)
    ).fetchall()
    conn.close()
    return rows


def get_runs_for_group(group_id: int) -> list[dict]:
    """Every run in a batch, oldest first, with the agent and customer names joined in.

    Ordered by id so the response lines up with the order the client sent its targets.
    """
    conn = get_conn()
    rows = conn.execute(
        """SELECT r.*, a.name AS agent_name, c.name AS customer_name
           FROM runs r
           JOIN agents a               ON a.id = r.agent_id
           LEFT JOIN customer_agents ca ON ca.id = r.customer_agent_id
           LEFT JOIN customers c        ON c.id = ca.customer_id
           WHERE r.group_id = %s
           ORDER BY r.id""",
        (group_id,),
    ).fetchall()
    conn.close()
    return rows


def run_group_exists(group_id: int) -> bool:
    conn = get_conn()
    row = conn.execute("SELECT id FROM run_groups WHERE id = %s", (group_id,)).fetchone()
    conn.close()
    return row is not None


def update_run(
    run_id: int,
    status: str | None = None,
    reliability_score: float | None = None,
    breakdown_json: str | None = None,
    finished: bool = False,
    report_pdf_key: str | None = None,
) -> None:
    sets, vals = [], []
    if status is not None:
        sets.append("status = %s"); vals.append(status)
    if reliability_score is not None:
        sets.append("reliability_score = %s"); vals.append(reliability_score)
    if breakdown_json is not None:
        sets.append("breakdown_json = %s"); vals.append(breakdown_json)
    if finished:
        sets.append("finished_at = %s"); vals.append(now_iso())
    if report_pdf_key is not None:
        sets.append("report_pdf_key = %s"); vals.append(report_pdf_key)
    if not sets:
        return
    vals.append(run_id)
    conn = get_conn()
    conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id = %s", vals)
    conn.commit()
    conn.close()


def get_run(run_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM runs WHERE id = %s", (run_id,)).fetchone()
    conn.close()
    return row


def insert_scenario(run_id: int, s: dict) -> int:
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO scenarios
           (run_id, title, user_goal, test_type, assigned_fault,
            expected_behavior, seed_turns_json)
           VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (run_id, s.get("title"), s.get("user_goal"), s.get("test_type"),
         s.get("assigned_fault"), s.get("expected_behavior"),
         _json.dumps(s.get("seed_turns", []))),
    )
    sid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return sid


def replace_scenarios(run_id: int, scenarios: list[dict]) -> list[int]:
    """Make `scenarios` the run's scenario set. Returns the new ids, in input order.

    Safe to call twice: the run's existing scenarios are removed first, so a re-executed
    persist step converges instead of duplicating the whole suite. Scenario titles are
    LLM-generated and do collide within a single run, so there is no usable natural key
    here — replacing the set is what makes this idempotent.

    Must run BEFORE any conversation exists for the run (it does: scenarios are persisted
    in stage 3, conversations are created in stage 4). If that order is ever broken the
    delete hits the conversations foreign key and fails loudly — far better than silently
    duplicating a suite.
    """
    conn = get_conn()
    conn.execute("DELETE FROM scenarios WHERE run_id = %s", (run_id,))
    ids: list[int] = []
    for s in scenarios:
        cur = conn.execute(
            """INSERT INTO scenarios
               (run_id, title, user_goal, test_type, assigned_fault,
                expected_behavior, seed_turns_json, customer_context, max_turns,
                flow_id, node_id, node_script_json, verbatim)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
            (run_id, s.get("title"), s.get("user_goal"), s.get("test_type"),
             s.get("assigned_fault"), s.get("expected_behavior"),
             _json.dumps(s.get("seed_turns", [])), s.get("customer_context"), s.get("max_turns"),
             # Phase 3 (flow-node tests only): which flow/node this scenario was authored
             # from, and its rich per-turn script. None/NULL for every ordinary scenario,
             # which simply doesn't carry these keys — no behavior change for them.
             s.get("flow_id"), s.get("node_id"), s.get("node_script_json"),
             bool(s.get("verbatim"))),
        )
        ids.append(cur.fetchone()["id"])
    conn.commit()
    conn.close()
    return ids


def insert_conversation(
    run_id: int, scenario_id: int, imported_call_id: int | None = None
) -> int:
    """`imported_call_id` links an analysis of a real call to that call's record."""
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO conversations (run_id, scenario_id, imported_call_id)
           VALUES (%s, %s, %s) RETURNING id""",
        (run_id, scenario_id, imported_call_id),
    )
    cid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return cid


def get_or_create_conversation(
    run_id: int, scenario_id: int, idem_key: str | None = None
) -> int:
    """Conversation id for this scenario, creating it only the first time.

    The same `idem_key` always resolves to the same row, so a re-executed scenario
    reuses its conversation instead of leaving an orphan behind. Pass `idem_key=None`
    (the default) when a NEW conversation is genuinely wanted — that is what replay
    does — in which case this is just `insert_conversation`.
    """
    if idem_key is None:
        return insert_conversation(run_id, scenario_id)

    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO conversations (run_id, scenario_id, idem_key)
           VALUES (%s, %s, %s)
           ON CONFLICT (idem_key) DO UPDATE SET run_id = EXCLUDED.run_id
           RETURNING id""",
        (run_id, scenario_id, idem_key),
    )
    cid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return cid


def clear_messages(conversation_id: int) -> int:
    """Drop a conversation's transcript so a re-executed scenario writes a clean one.

    A retry restarts turn numbering at 0, but the transcript can legitimately diverge
    mid-way (the adaptive follow-up is LLM-generated), so overwriting turn by turn could
    strand tail turns from a longer earlier attempt. Clearing first avoids that.
    """
    conn = get_conn()
    n = conn.execute(
        "DELETE FROM messages WHERE conversation_id = %s", (conversation_id,)
    ).rowcount
    conn.commit()
    conn.close()
    return n


def insert_message(
    conversation_id: int, turn_index: int, role: str, content: str, trace: dict | None
) -> int:
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO messages (conversation_id, turn_index, role, content, trace_json)
           VALUES (%s,%s,%s,%s,%s) RETURNING id""",
        (conversation_id, turn_index, role, content,
         _json.dumps(trace) if trace is not None else None),
    )
    mid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return mid


def get_scenario(scenario_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM scenarios WHERE id = %s", (scenario_id,)).fetchone()
    conn.close()
    return row


def get_conversation(conversation_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM conversations WHERE id = %s", (conversation_id,)).fetchone()
    conn.close()
    return row


def get_conversations_for_run(run_id: int) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM conversations WHERE run_id = %s ORDER BY id", (run_id,)
    ).fetchall()
    conn.close()
    return rows


def get_messages(conversation_id: int) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM messages WHERE conversation_id = %s ORDER BY turn_index, id",
        (conversation_id,),
    ).fetchall()
    conn.close()
    return rows


def update_conversation_verdict(
    conversation_id: int,
    verdict: str,
    severity: str | None,
    recovered: bool | None,
    scores: dict | None,
    evidence: str | None,
) -> None:
    conn = get_conn()
    conn.execute(
        """UPDATE conversations
           SET verdict=%s, severity=%s, recovered=%s, scores_json=%s, evidence=%s
           WHERE id=%s""",
        (verdict, severity,
         (None if recovered is None else (1 if recovered else 0)),
         _json.dumps(scores) if scores is not None else None,
         evidence, conversation_id),
    )
    conn.commit()
    conn.close()


def update_conversation_fix(
    conversation_id: int, explanation: str, suggested_fix: str, evidence: str | None
) -> None:
    conn = get_conn()
    if evidence is not None:
        conn.execute(
            "UPDATE conversations SET explanation=%s, suggested_fix=%s, evidence=%s WHERE id=%s",
            (explanation, suggested_fix, evidence, conversation_id),
        )
    else:
        conn.execute(
            "UPDATE conversations SET explanation=%s, suggested_fix=%s WHERE id=%s",
            (explanation, suggested_fix, conversation_id),
        )
    conn.commit()
    conn.close()


def build_conversation_payload(conversation_id: int) -> dict | None:
    """Assemble one conversation for the report: scenario meta + scores + messages+trace."""
    conv = get_conversation(conversation_id)
    if conv is None:
        return None
    conv = dict(conv)
    scenario = get_scenario(conv["scenario_id"])
    scenario = dict(scenario) if scenario else {}

    messages = []
    for m in get_messages(conversation_id):
        m = dict(m)
        trace = None
        if m.get("trace_json"):
            try:
                trace = _json.loads(m["trace_json"])
            except (_json.JSONDecodeError, TypeError):
                trace = None
        messages.append({
            "turn_index": m["turn_index"], "role": m["role"],
            "content": m["content"], "trace": trace,
        })

    call = None
    if conv.get("imported_call_id"):
        row = get_imported_call(conv["imported_call_id"])
        if row:
            call = {k: row[k] for k in (
                "external_id", "started_at", "ended_at", "duration_s", "flow",
                "flow_version", "direction", "language", "transport", "end_status",
                "disposition",
            )}

    scores = None
    if conv.get("scores_json"):
        try:
            scores = _json.loads(conv["scores_json"])
        except (_json.JSONDecodeError, TypeError):
            scores = None

    return {
        "id": conv["id"],
        "scenario_title": scenario.get("title"),
        "user_goal": scenario.get("user_goal"),
        "test_type": scenario.get("test_type"),
        "assigned_fault": scenario.get("assigned_fault"),
        "expected_behavior": scenario.get("expected_behavior"),
        # The source system's call id + the call's facts, for an analysed real call.
        "external_ref": (call or {}).get("external_id"),
        "call": call,
        "verdict": conv.get("verdict"),
        "severity": conv.get("severity"),
        "recovered": (None if conv.get("recovered") is None else bool(conv["recovered"])),
        "scores": scores,
        "explanation": conv.get("explanation"),
        "suggested_fix": conv.get("suggested_fix"),
        "evidence": conv.get("evidence"),
        "messages": messages,
    }


def run_counts(run_id: int) -> dict:
    conn = get_conn()
    scen = conn.execute("SELECT COUNT(*) c FROM scenarios WHERE run_id=%s", (run_id,)).fetchone()["c"]
    convs = conn.execute("SELECT COUNT(*) c FROM conversations WHERE run_id=%s", (run_id,)).fetchone()["c"]
    msgs = conn.execute(
        "SELECT COUNT(*) c FROM messages m JOIN conversations c ON m.conversation_id=c.id WHERE c.run_id=%s",
        (run_id,),
    ).fetchone()["c"]
    judged = conn.execute(
        "SELECT COUNT(*) c FROM conversations WHERE run_id=%s AND verdict IS NOT NULL", (run_id,)
    ).fetchone()["c"]
    conn.close()
    return {"scenarios": scen, "conversations": convs, "messages": msgs, "judged": judged}


# ---------------------------------------------------------------------------
# Customer -> agent -> test cases.
# ---------------------------------------------------------------------------
def get_or_create_customer(name: str) -> int:
    """Customer id for `name`, inserting the row the first time. Idempotent."""
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO customers (name, created_at) VALUES (%s, %s)
           ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
           RETURNING id""",
        (name, now_iso()),
    )
    cid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return cid


def get_agent_by_name_and_endpoint(
    name: str, endpoint_url: str, environment: str = MIRROR_ENVIRONMENT,
) -> dict | None:
    """The agent row registered with this exact name, and this endpoint in `environment`.

    Reconnecting the same agent must reuse its row so its customer context and stored
    test cases stay attached instead of forking a duplicate.
    """
    conn = get_conn()
    row = conn.execute(
        """SELECT a.* FROM agents a
           JOIN agent_environments e ON e.agent_id = a.id AND e.environment = %s
           WHERE a.name = %s AND e.endpoint_url = %s ORDER BY a.id LIMIT 1""",
        (environment, name, endpoint_url),
    ).fetchone()
    conn.close()
    return row


def get_agent_by_name(name: str) -> dict | None:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM agents WHERE name = %s ORDER BY id LIMIT 1", (name,)
    ).fetchone()
    conn.close()
    return row


def get_or_create_customer_agent(customer_id: int, agent_id: int, environment: str = "dev") -> int:
    """Id of the customer-agent testing context, inserting it the first time.

    This row — not the agent — is what test cases hang off, so the same agent
    onboarded for two customers stays two separate contexts.
    """
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO customer_agents (customer_id, agent_id, environment, created_at)
           VALUES (%s, %s, %s, %s)
           ON CONFLICT (customer_id, agent_id, environment)
           DO UPDATE SET customer_id = EXCLUDED.customer_id
           RETURNING id""",
        (customer_id, agent_id, environment, now_iso()),
    )
    caid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return caid


def list_customer_agents(environment: str | None = None) -> list[dict]:
    """Every customer-agent combination (in `environment`, when given), with the customer,
    agent names, modality and kind joined in."""
    conn = get_conn()
    rows = conn.execute(
        """SELECT ca.id, ca.customer_id, ca.agent_id, ca.environment,
                  c.name AS customer_name, a.name AS agent_name, a.modality AS agent_modality,
                  a.kind AS agent_kind, a.tenant_id AS agent_tenant_id
           FROM customer_agents ca
           JOIN customers c ON c.id = ca.customer_id
           JOIN agents a    ON a.id = ca.agent_id
           WHERE %(env)s::text IS NULL OR ca.environment = %(env)s
           ORDER BY c.id, a.id""",
        {"env": environment},
    ).fetchall()
    conn.close()
    return rows


def insert_test_case(
    customer_agent_id: int,
    tc: dict,
    source: str = "ai",
    flow_id: int | None = None,
    node_id: str | None = None,
    node_script_json: str | None = None,
) -> int:
    """Store one generated/edited test case against a customer-agent combination.

    A single INSERT — it never touches any other test case already saved for this
    combination (contrast replace_test_cases, which replaces the whole suite).
    `flow_id`/`node_id`/`node_script_json` are set only for a flow-node test (Phase 3);
    every other caller omits them and the row keeps them NULL, unchanged from before
    these columns existed.
    """
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO test_cases
           (customer_agent_id, title, user_goal, test_type, assigned_fault,
            expected_behavior, seed_turns_json, source, created_at,
            flow_id, node_id, node_script_json)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (customer_agent_id, tc.get("title"), tc.get("user_goal"), tc.get("test_type"),
         tc.get("assigned_fault"), tc.get("expected_behavior"),
         _json.dumps(tc.get("seed_turns", [])), source, now_iso(),
         flow_id, node_id, node_script_json),
    )
    tid = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return tid


def update_test_case(test_case_id: int, tc: dict, node_script_json: str | None = None) -> None:
    """Update an existing test_cases row in place, keeping its id.

    Used for re-saving a flow-node test after an edit/regenerate: reuses the row a
    prior save already created instead of inserting a duplicate (contrast
    insert_test_case, which always creates a new row).
    """
    conn = get_conn()
    conn.execute(
        """UPDATE test_cases
           SET title=%s, user_goal=%s, test_type=%s, assigned_fault=%s,
               expected_behavior=%s, seed_turns_json=%s, node_script_json=%s
           WHERE id=%s""",
        (tc.get("title"), tc.get("user_goal"), tc.get("test_type"), tc.get("assigned_fault"),
         tc.get("expected_behavior"), _json.dumps(tc.get("seed_turns", [])), node_script_json,
         test_case_id),
    )
    conn.commit()
    conn.close()


def get_test_case(test_case_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM test_cases WHERE id = %s", (test_case_id,)).fetchone()
    conn.close()
    return row


def get_customer_agent(customer_agent_id: int) -> dict | None:
    """One customer-agent combination with the customer, agent names, and modality joined in."""
    conn = get_conn()
    row = conn.execute(
        """SELECT ca.id, ca.customer_id, ca.agent_id, ca.environment,
                  c.name AS customer_name, a.name AS agent_name, a.modality AS agent_modality
           FROM customer_agents ca
           JOIN customers c ON c.id = ca.customer_id
           JOIN agents a    ON a.id = ca.agent_id
           WHERE ca.id = %s""",
        (customer_agent_id,),
    ).fetchone()
    conn.close()
    return row


def get_customer_agent_by_agent_id(
    agent_id: int, environment: str = MIRROR_ENVIRONMENT,
) -> dict | None:
    """The first customer-agent context for this agent, if one already exists.

    Same joined shape as get_customer_agent, filtered by agent instead of by combo id.
    Used when saving a flow-node test (Phase 3) so it attaches to a genuine existing
    customer context when there is one, rather than unconditionally minting a new
    "New Customer N" the way default_customer_agent does for an agent with none yet.
    """
    conn = get_conn()
    row = conn.execute(
        """SELECT ca.id, ca.customer_id, ca.agent_id, ca.environment,
                  c.name AS customer_name, a.name AS agent_name, a.modality AS agent_modality
           FROM customer_agents ca
           JOIN customers c ON c.id = ca.customer_id
           JOIN agents a    ON a.id = ca.agent_id
           WHERE ca.agent_id = %s AND ca.environment = %s
           ORDER BY ca.id LIMIT 1""",
        (agent_id, environment),
    ).fetchone()
    conn.close()
    return row


def default_customer_agent(agent_id: int, environment: str = MIRROR_ENVIRONMENT) -> int:
    """The customer-agent context for an agent connected through "Connect Your AI Agent".

    Test cases hang off a customer_agents row, and these agents have no customer yet, so
    each one gets its own generated "New Customer N". Creating this row is what makes the
    agent show up in Existing Agent Testing — which is why it happens on save, not on
    connect. Reused on every later save, so revisiting the flow adds no duplicates.

    One context per environment. An agent that already has its "New Customer N" in
    another environment keeps the same customer here, so it reads the same everywhere.
    """
    conn = get_conn()
    like = f"{NEW_CUSTOMER_PREFIX} %"
    existing = conn.execute(
        """SELECT ca.id, ca.customer_id, ca.environment FROM customer_agents ca
           JOIN customers c ON c.id = ca.customer_id
           WHERE ca.agent_id = %s AND c.name LIKE %s
           ORDER BY (ca.environment = %s) DESC, ca.id LIMIT 1""",
        (agent_id, like, environment),
    ).fetchone()
    if existing and existing["environment"] == environment:
        conn.close()
        return existing["id"]
    if existing:
        conn.close()
        return get_or_create_customer_agent(existing["customer_id"], agent_id, environment)
    # First save for this agent — take the next free number.
    taken = conn.execute("SELECT name FROM customers WHERE name LIKE %s", (like,)).fetchall()
    conn.close()
    used = [
        int(tail) for r in taken
        if (tail := r["name"][len(NEW_CUSTOMER_PREFIX):].strip()).isdigit()
    ]
    name = f"{NEW_CUSTOMER_PREFIX} {max(used, default=0) + 1}"
    return get_or_create_customer_agent(get_or_create_customer(name), agent_id, environment)


def replace_test_cases(customer_agent_id: int, cases: list[dict], sources: list[str] | None = None) -> int:
    """Make `cases` the stored suite for THIS combination only. Returns how many were saved.

    Scoped by customer_agent_id, so saving Customer 1 / NorthBank never touches
    Customer 2 / NorthBank. Replaces in one transaction.
    """
    conn = get_conn()
    conn.execute("DELETE FROM test_cases WHERE customer_agent_id = %s", (customer_agent_id,))
    ts = now_iso()
    for i, tc in enumerate(cases):
        source = (sources[i] if sources and i < len(sources) else None) or "ai"
        conn.execute(
            """INSERT INTO test_cases
               (customer_agent_id, title, user_goal, test_type, assigned_fault,
                expected_behavior, seed_turns_json, source, created_at, customer_context, max_turns,
                verbatim)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (customer_agent_id, tc.get("title"), tc.get("user_goal"), tc.get("test_type"),
             tc.get("assigned_fault"), tc.get("expected_behavior"),
             _json.dumps(tc.get("seed_turns", [])), source, ts,
             tc.get("customer_context"), tc.get("max_turns"), bool(tc.get("verbatim"))),
        )
    conn.commit()
    conn.close()
    return len(cases)


def get_test_cases(customer_agent_id: int) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM test_cases WHERE customer_agent_id = %s ORDER BY id",
        (customer_agent_id,),
    ).fetchall()
    conn.close()
    return rows


# ---------------------------------------------------------------------------
# Flow-aware / node-based voice testing — Phase 1 (upload/parse/store/display only).
# ---------------------------------------------------------------------------
def insert_agent_flow(
    agent_id: int,
    name: str,
    source_format: str,
    raw_source: str,
    nodes: list[dict],
    edges: list[dict],
    extraction_method: str = "deterministic",
    environment: str = MIRROR_ENVIRONMENT,
) -> int:
    """Store one uploaded+parsed flow definition as a new version for this agent."""
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO agent_flows
           (agent_id, name, source_format, raw_source, nodes_json, edges_json,
            created_at, extraction_method, environment)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (agent_id, name, source_format, raw_source,
         _json.dumps(nodes), _json.dumps(edges), now_iso(), extraction_method, environment),
    )
    flow_id = cur.fetchone()["id"]
    conn.commit()
    conn.close()
    return flow_id


def list_agent_flows(agent_id: int, environment: str = MIRROR_ENVIRONMENT) -> list[dict]:
    """Every uploaded flow version for this agent, newest first. No nodes/edges payload
    — callers wanting those fetch the single flow via get_agent_flow.
    """
    conn = get_conn()
    rows = conn.execute(
        """SELECT id, agent_id, name, source_format, created_at, extraction_method, environment
           FROM agent_flows WHERE agent_id = %s AND environment = %s ORDER BY id DESC""",
        (agent_id, environment),
    ).fetchall()
    conn.close()
    return rows


def get_agent_flow(flow_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM agent_flows WHERE id = %s", (flow_id,)).fetchone()
    conn.close()
    return row


def insert_flow_scenarios(flow_id: int, scenarios: list[dict]) -> int:
    """Save planned flow scenarios for one flow, in one transaction. Additive and
    idempotent: a scenario whose (flow_id, scenario_key) is already stored is skipped,
    never overwritten or duplicated. Returns how many rows were newly inserted.

    Each scenario dict carries: id (-> scenario_key), category, name, path,
    covered_edges, covered_terminals, contains_retry — the preview response's shape.
    """
    conn = get_conn()
    inserted = 0
    ts = now_iso()
    for s in scenarios:
        cur = conn.execute(
            """INSERT INTO flow_scenarios
               (flow_id, scenario_key, category, name, test_goal, path_json,
                covered_edges_json, covered_terminals_json, contains_retry, created_at)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (flow_id, scenario_key) DO NOTHING""",
            (flow_id, s["id"], s["category"], s["name"], s.get("test_goal"),
             _json.dumps(s["path"]), _json.dumps(s["covered_edges"]),
             _json.dumps(s["covered_terminals"]), bool(s["contains_retry"]), ts),
        )
        inserted += cur.rowcount
    conn.commit()
    conn.close()
    return inserted


def get_flow_scenario(flow_id: int, scenario_key: str) -> dict | None:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM flow_scenarios WHERE flow_id = %s AND scenario_key = %s",
        (flow_id, scenario_key),
    ).fetchone()
    conn.close()
    return row


def upsert_flow_scenario_script(flow_id: int, scenario: dict, test_goal: str, turns: list[dict]) -> dict:
    """Save one scenario with its reviewed script: inserts the scenario if it isn't
    saved yet, otherwise updates ONLY its test_goal/script — path, category and name
    are never rewritten. Same (flow_id, scenario_key) key as insert_flow_scenarios, so
    repeated saves converge on one row. Returns the stored row."""
    conn = get_conn()
    row = conn.execute(
        """INSERT INTO flow_scenarios
           (flow_id, scenario_key, category, name, test_goal, path_json,
            covered_edges_json, covered_terminals_json, contains_retry, created_at, script_json)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (flow_id, scenario_key) DO UPDATE
               SET test_goal = EXCLUDED.test_goal, script_json = EXCLUDED.script_json
           RETURNING *""",
        (flow_id, scenario["id"], scenario["category"], scenario["name"], test_goal,
         _json.dumps(scenario["path"]), _json.dumps(scenario["covered_edges"]),
         _json.dumps(scenario["covered_terminals"]), bool(scenario["contains_retry"]),
         now_iso(), _json.dumps(turns)),
    ).fetchone()
    conn.commit()
    conn.close()
    return row


def delete_flow_scenario(flow_id: int, scenario_key: str) -> bool:
    """Remove one saved flow scenario (and its script). Touches nothing else — not the
    flow, not test_cases, not runs. Returns whether a row was deleted."""
    conn = get_conn()
    cur = conn.execute(
        "DELETE FROM flow_scenarios WHERE flow_id = %s AND scenario_key = %s",
        (flow_id, scenario_key),
    )
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def list_flow_scenarios(flow_id: int) -> list[dict]:
    """Every saved scenario for this flow, in the order it was saved."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM flow_scenarios WHERE flow_id = %s ORDER BY id", (flow_id,)
    ).fetchall()
    conn.close()
    return rows


# ---------------------------------------------------------------------------
# Call sources — where an agent's recorded real calls live (one per agent)
# ---------------------------------------------------------------------------
def get_call_source(source_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM call_sources WHERE id = %s", (source_id,)).fetchone()
    conn.close()
    return row


def get_call_source_for_agent(agent_id: int, environment: str = "dev") -> dict | None:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM call_sources WHERE agent_id = %s AND environment = %s",
        (agent_id, environment),
    ).fetchone()
    conn.close()
    return row


def upsert_call_source(
    agent_id: int, name: str, base_url: str, token: str | None,
    list_path: str, call_path: str, mapping: dict, headers: dict | None = None,
    environment: str = "dev",
) -> dict:
    """Create or replace the agent's call source. `token=None` keeps the saved token, so
    editing the name, URL, paths or mapping never makes the user paste the token again."""
    now = now_iso()
    conn = get_conn()
    row = conn.execute(
        """INSERT INTO call_sources
               (agent_id, environment, name, base_url, token, list_path, call_path,
                mapping_json, headers_json, created_at, updated_at)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (agent_id, environment) DO UPDATE SET
               name = EXCLUDED.name,
               base_url = EXCLUDED.base_url,
               token = COALESCE(EXCLUDED.token, call_sources.token),
               list_path = EXCLUDED.list_path,
               call_path = EXCLUDED.call_path,
               mapping_json = EXCLUDED.mapping_json,
               headers_json = EXCLUDED.headers_json,
               updated_at = EXCLUDED.updated_at
           RETURNING *""",
        (agent_id, environment, name, base_url, token, list_path, call_path, _json.dumps(mapping),
         _json.dumps(headers or {}), now, now),
    ).fetchone()
    conn.commit()
    conn.close()
    return row


def delete_call_source(agent_id: int, environment: str = "dev") -> bool:
    conn = get_conn()
    cur = conn.execute(
        "DELETE FROM call_sources WHERE agent_id = %s AND environment = %s",
        (agent_id, environment),
    )
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def list_call_sources(environment: str | None = None) -> list[dict]:
    """Every call source (in `environment`, when given) with its agent's name and kind,
    newest first."""
    conn = get_conn()
    rows = conn.execute(
        """SELECT cs.*, a.name AS agent_name, a.kind AS agent_kind, a.tenant_id AS agent_tenant_id
           FROM call_sources cs JOIN agents a ON a.id = cs.agent_id
           WHERE %(env)s::text IS NULL OR cs.environment = %(env)s
           ORDER BY cs.updated_at DESC""",
        {"env": environment},
    ).fetchall()
    conn.close()
    return rows


def get_agent_by_name_and_kind(name: str, kind: str) -> dict | None:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM agents WHERE lower(name) = lower(%s) AND kind = %s ORDER BY id LIMIT 1",
        (name, kind),
    ).fetchone()
    conn.close()
    return row


# ---------------------------------------------------------------------------
# Imported real calls — one record per call per agent; each analysis links to it
# ---------------------------------------------------------------------------
IMPORTED_CALL_COLUMNS = (
    "started_at", "ended_at", "duration_s", "flow", "flow_version", "direction",
    "language", "transport", "end_status", "disposition", "fields_json", "people_hidden",
)


def upsert_imported_call(
    agent_id: int, external_id: str, call_source_id: int | None,
    source_format: str | None, facts: dict, environment: str = "dev",
) -> int:
    """Create the call's record, or refresh it when the call is analysed again.

    Unique on (agent_id, environment, external_id): re-importing a call never creates a second record.
    `facts` holds IMPORTED_CALL_COLUMNS (already redacted). Returns the record id.
    """
    now = now_iso()
    cols = ", ".join(IMPORTED_CALL_COLUMNS)
    placeholders = ", ".join(["%s"] * len(IMPORTED_CALL_COLUMNS))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in IMPORTED_CALL_COLUMNS)
    conn = get_conn()
    row = conn.execute(
        f"""INSERT INTO imported_calls
               (agent_id, environment, external_id, call_source_id, source_format, {cols},
                imported_at, last_imported_at)
            VALUES (%s, %s, %s, %s, %s, {placeholders}, %s, %s)
            ON CONFLICT (agent_id, environment, external_id) DO UPDATE SET
               call_source_id = EXCLUDED.call_source_id,
               source_format = EXCLUDED.source_format,
               {updates},
               last_imported_at = EXCLUDED.last_imported_at
            RETURNING id""",
        (agent_id, environment, external_id, call_source_id, source_format,
         *(facts.get(c) for c in IMPORTED_CALL_COLUMNS), now, now),
    ).fetchone()
    conn.commit()
    conn.close()
    return row["id"]


def get_imported_call(imported_call_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM imported_calls WHERE id = %s", (imported_call_id,)
    ).fetchone()
    conn.close()
    return row


def imported_call_history(
    agent_id: int, external_ids: list[str], environment: str = "dev",
) -> dict[str, dict]:
    """For each call id already analysed for this agent: how many times, and the latest
    finished verdict, and the run holding that verdict (its saved report). Calls never
    analysed are absent."""
    if not external_ids:
        return {}
    conn = get_conn()
    rows = conn.execute(
        """SELECT ic.external_id,
                  COUNT(c.id) AS times_analysed,
                  (ARRAY_AGG(c.verdict ORDER BY c.id DESC)
                     FILTER (WHERE c.verdict IS NOT NULL))[1] AS last_verdict,
                  (ARRAY_AGG(c.severity ORDER BY c.id DESC)
                     FILTER (WHERE c.verdict IS NOT NULL))[1] AS last_severity,
                  (ARRAY_AGG(c.run_id ORDER BY c.id DESC)
                     FILTER (WHERE c.verdict IS NOT NULL))[1] AS last_run_id
           FROM imported_calls ic
           LEFT JOIN conversations c ON c.imported_call_id = ic.id
           WHERE ic.agent_id = %s AND ic.environment = %s AND ic.external_id = ANY(%s)
           GROUP BY ic.external_id""",
        (agent_id, environment, list(external_ids)),
    ).fetchall()
    conn.close()
    return {r["external_id"]: dict(r) for r in rows}


def get_run_source(run_id: int) -> str:
    """'test' or 'imported'. 'test' for an unknown run, the column's own default."""
    conn = get_conn()
    row = conn.execute("SELECT source FROM runs WHERE id = %s", (run_id,)).fetchone()
    conn.close()
    return (row or {}).get("source") or "test"


# ---------------------------------------------------------------------------
# Copying an agent's setup from one environment to another
# ---------------------------------------------------------------------------
def _insert_copy(conn, table: str, row: dict, overrides: dict) -> int:
    """Insert a copy of `row` into `table` (new id) with `overrides` applied."""
    data = {k: v for k, v in dict(row).items() if k != "id"}
    data.update(overrides)
    cols = list(data)
    return conn.execute(
        f"INSERT INTO {table} ({", ".join(cols)}) VALUES ({", ".join(["%s"] * len(cols))}) RETURNING id",
        tuple(data[c] for c in cols),
    ).fetchone()["id"]


class EnvironmentCopyError(Exception):
    """The copy cannot be made as asked (message says why)."""


def copy_agent_environment(
    agent_id: int, source: str, target: str, connection: dict,
) -> dict:
    """Set the agent up in `target` from its `source` setup, in one transaction.

    Copies the settings (with `connection` — at least the target's own endpoint_url and
    auth_header — applied on top, so the target never silently points at the source's
    deployment), every flow (with its saved scenarios), and each customer context's test
    cases (flow-node test cases re-pointed at the copied flows). The call source is NOT
    copied: it is where that environment's real calls live, so it is set up on its own.

    Refuses when `target` is already set up. Returns how much was copied.
    """
    conn = get_conn()
    try:
        src = conn.execute(
            "SELECT * FROM agent_environments WHERE agent_id = %s AND environment = %s",
            (agent_id, source),
        ).fetchone()
        if src is None:
            raise EnvironmentCopyError(f"the agent is not set up in {source}")
        if conn.execute(
            "SELECT 1 FROM agent_environments WHERE agent_id = %s AND environment = %s",
            (agent_id, target),
        ).fetchone():
            raise EnvironmentCopyError(f"the agent is already set up in {target}")

        settings = {c: src[c] for c in ENV_SETTINGS}
        settings.update({k: v for k, v in connection.items() if k in ENV_SETTINGS})
        _upsert_env_row(conn, agent_id, target, settings)

        flow_ids: dict[int, int] = {}
        flows = conn.execute(
            "SELECT * FROM agent_flows WHERE agent_id = %s AND environment = %s ORDER BY id",
            (agent_id, source),
        ).fetchall()
        scenarios_copied = 0
        for f in flows:
            new_id = _insert_copy(conn, "agent_flows", f, {"environment": target})
            flow_ids[f["id"]] = new_id
            for fs in conn.execute(
                "SELECT * FROM flow_scenarios WHERE flow_id = %s ORDER BY id", (f["id"],)
            ).fetchall():
                _insert_copy(conn, "flow_scenarios", fs, {"flow_id": new_id})
                scenarios_copied += 1

        cases_copied = 0
        now = now_iso()
        for ca in conn.execute(
            "SELECT * FROM customer_agents WHERE agent_id = %s AND environment = %s ORDER BY id",
            (agent_id, source),
        ).fetchall():
            new_ca = conn.execute(
                """INSERT INTO customer_agents (customer_id, agent_id, environment, created_at)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (customer_id, agent_id, environment)
                   DO UPDATE SET customer_id = EXCLUDED.customer_id RETURNING id""",
                (ca["customer_id"], agent_id, target, now),
            ).fetchone()["id"]
            if conn.execute(
                "SELECT 1 FROM test_cases WHERE customer_agent_id = %s LIMIT 1", (new_ca,)
            ).fetchone():
                continue  # the target context already has its own suite: keep it
            for tc in conn.execute(
                "SELECT * FROM test_cases WHERE customer_agent_id = %s ORDER BY id", (ca["id"],)
            ).fetchall():
                overrides = {"customer_agent_id": new_ca, "created_at": now}
                if tc.get("flow_id") is not None:
                    overrides["flow_id"] = flow_ids.get(tc["flow_id"])
                _insert_copy(conn, "test_cases", tc, overrides)
                cases_copied += 1

        conn.commit()
        return {
            "environment": target,
            "copied_from": source,
            "flows": len(flows),
            "flow_scenarios": scenarios_copied,
            "test_cases": cases_copied,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tenants and API tokens (migration 0008). A token is an admin (every tenant, every
# environment) or belongs to one tenant with the environments it may test in. Only the
# token's SHA-256 fingerprint is stored (app.auth.hash_token).
# ---------------------------------------------------------------------------
# The "default" tenant (migration 0008 creates it first, and agents.tenant_id defaults to
# it): every agent that existed before tenants, and any agent added without one.
DEFAULT_TENANT_ID = 1

def list_tenants() -> list[dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM tenants ORDER BY id").fetchall()
    conn.close()
    return rows


def get_tenant(tenant_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM tenants WHERE id = %s", (tenant_id,)).fetchone()
    conn.close()
    return row


def save_tenant(name: str, tenant_id: int | None = None) -> dict:
    """Create a tenant, or rename tenant `tenant_id`. Raises psycopg.errors.UniqueViolation
    for a name already taken."""
    conn = get_conn()
    if tenant_id is None:
        row = conn.execute(
            "INSERT INTO tenants (name, created_at) VALUES (%s, %s) RETURNING *",
            (name, now_iso()),
        ).fetchone()
    else:
        row = conn.execute(
            "UPDATE tenants SET name = %s WHERE id = %s RETURNING *", (name, tenant_id)
        ).fetchone()
    conn.commit()
    conn.close()
    return row


_TOKEN_SELECT = """SELECT t.*, tn.name AS tenant_name
                   FROM api_tokens t LEFT JOIN tenants tn ON tn.id = t.tenant_id"""


def insert_api_token(
    name: str, token_hash: str, tenant_id: int | None, is_admin: bool,
    environments: list[str], expires_at: str | None,
) -> dict:
    conn = get_conn()
    token_id = conn.execute(
        """INSERT INTO api_tokens
               (name, token_hash, tenant_id, is_admin, environments, expires_at, created_at)
           VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (name, token_hash, None if is_admin else tenant_id, is_admin, environments,
         expires_at, now_iso()),
    ).fetchone()["id"]
    row = conn.execute(f"{_TOKEN_SELECT} WHERE t.id = %s", (token_id,)).fetchone()
    conn.commit()
    conn.close()
    return row


def get_api_token(token_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute(f"{_TOKEN_SELECT} WHERE t.id = %s", (token_id,)).fetchone()
    conn.close()
    return row


def get_api_token_by_hash(token_hash: str) -> dict | None:
    conn = get_conn()
    row = conn.execute(f"{_TOKEN_SELECT} WHERE t.token_hash = %s", (token_hash,)).fetchone()
    conn.close()
    return row


def list_api_tokens() -> list[dict]:
    """Every token, newest first (the admin screen's list)."""
    conn = get_conn()
    rows = conn.execute(f"{_TOKEN_SELECT} ORDER BY t.id DESC").fetchall()
    conn.close()
    return rows


_TOKEN_EDITABLE = ("name", "tenant_id", "is_admin", "environments", "expires_at", "revoked_at")


def update_api_token(token_id: int, fields: dict) -> dict | None:
    """Change the given fields (name, tenant_id, is_admin, environments, expires_at,
    revoked_at). An admin token has no tenant. Returns the token, or None if unknown."""
    fields = {k: v for k, v in fields.items() if k in _TOKEN_EDITABLE}
    if fields.get("is_admin"):
        fields["tenant_id"] = None
    conn = get_conn()
    if fields:
        conn.execute(
            f"UPDATE api_tokens SET {', '.join(f'{k} = %s' for k in fields)} WHERE id = %s",
            (*fields.values(), token_id),
        )
    row = conn.execute(f"{_TOKEN_SELECT} WHERE t.id = %s", (token_id,)).fetchone()
    conn.commit()
    conn.close()
    return row


def list_api_token_hashes() -> list[str]:
    """Fingerprints of every token not revoked (Temporal proofs are checked against them;
    expiry is checked on the matching token)."""
    conn = get_conn()
    rows = conn.execute("SELECT token_hash FROM api_tokens WHERE revoked_at IS NULL").fetchall()
    conn.close()
    return [r["token_hash"] for r in rows]


def touch_api_token(token_id: int) -> None:
    """Record that the token was just used."""
    conn = get_conn()
    conn.execute("UPDATE api_tokens SET last_used_at = %s WHERE id = %s", (now_iso(), token_id))
    conn.commit()
    conn.close()


# What a URL's id belongs to, for app.access: (tenant_id, environment) per matching row.
# Environment is NULL for an agent (it exists in several environments).
_ACCESS_SCOPE = {
    "agent_id": "SELECT tenant_id, NULL AS environment FROM agents WHERE id = %s",
    "run_id": """SELECT a.tenant_id, r.environment FROM runs r
                 JOIN agents a ON a.id = r.agent_id WHERE r.id = %s""",
    "group_id": """SELECT a.tenant_id, r.environment FROM runs r
                   JOIN agents a ON a.id = r.agent_id WHERE r.group_id = %s""",
    "flow_id": """SELECT a.tenant_id, f.environment FROM agent_flows f
                  JOIN agents a ON a.id = f.agent_id WHERE f.id = %s""",
    "customer_agent_id": """SELECT a.tenant_id, ca.environment FROM customer_agents ca
                            JOIN agents a ON a.id = ca.agent_id WHERE ca.id = %s""",
    "conversation_id": """SELECT a.tenant_id, r.environment FROM conversations c
                          JOIN runs r ON r.id = c.run_id
                          JOIN agents a ON a.id = r.agent_id WHERE c.id = %s""",
}


def access_scope(param: str, value: int) -> list[dict]:
    """[{tenant_id, environment}, ...] of whatever `param` = `value` names; [] if nothing."""
    conn = get_conn()
    rows = conn.execute(_ACCESS_SCOPE[param], (value,)).fetchall()
    conn.close()
    return rows
