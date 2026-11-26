"""Tests for calling AgentShield through Temporal (Maya's self-healing loop).

1. Token proofs (app.temporal.auth): signing, checking, the HTTP middleware.
2. Batch setup (app.core.launch), shared by POST /runs and create_test_batch.
3. The result a Temporal caller gets back (app.core.report.result_summary).
4. End to end on a real local Temporal dev server: AgentShieldTestWorkflow and the token
   check, with stub activities in place of PostgreSQL / LLM / agent calls. Skipped when
   the `temporal` CLI isn't installed.

The run_groups.request_id migration is tested in tests/test_migrations.py.
"""
import json
import shutil
import uuid
from datetime import timedelta

import pytest
from temporalio import activity, workflow
from temporalio.client import Client, WorkflowFailureError
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from app import auth
from app.core import launch, report
from app.temporal import auth as tauth
from app.temporal.auth import AgentShieldAuthInterceptor, AuthWorkerInterceptor, verify_caller
from app.temporal.workflows import (
    AgentShieldTestWorkflow, AgentTestWorkflow, RunGroupWorkflow, check_request,
)

TOKEN = "maya-loop-token-0123456789abcdef"
QUEUE = "agentshield-test"
TEMPORAL = shutil.which("temporal")
needs_temporal = pytest.mark.skipif(TEMPORAL is None, reason="temporal CLI not installed")


# ---------------------------------------------------------------------------
# 1. Token proofs
# ---------------------------------------------------------------------------
@pytest.fixture
def tokens_on(monkeypatch):
    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(auth, "_TOKENS", auth.parse_plain_tokens([TOKEN]))


@pytest.fixture
def tokens_off(monkeypatch):
    monkeypatch.setattr(auth, "_CONFIGURED", False)
    monkeypatch.setattr(auth, "_TOKENS", {})


def test_valid_proof_returns_token_name(tokens_on):
    proof = tauth.make_proof(TOKEN, "wf-1", now=1000)
    assert tauth.check_proof(proof, "wf-1", 1010, 300) == "api-token-1"


def test_proof_never_contains_the_token(tokens_on):
    proof = tauth.make_proof(TOKEN, "wf-1", now=1000)
    assert TOKEN not in repr(proof)
    assert auth.hash_token(TOKEN) not in repr(proof)


def test_hash_only_config_can_check_a_proof(monkeypatch):
    """A server with only API_TOKEN_HASHES (no raw tokens) still verifies proofs."""
    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(auth, "_TOKENS", auth.parse_token_hashes([f"maya:{auth.hash_token(TOKEN)}"]))
    proof = tauth.make_proof(TOKEN, "wf-1", now=1000)
    assert tauth.check_proof(proof, "wf-1", 1000, 300) == "maya"


@pytest.mark.parametrize("proof, wf, started, message", [
    (None, "wf-1", 1000, "missing"),
    ({"v": "v0"}, "wf-1", 1000, "missing"),
    ("PROOF", "wf-1", 1000, "different workflow"),
    ("PROOF", "wf-1", 1301, "too old"),
    ("PROOF", "wf-1", 699, "too old"),
])
def test_bad_proofs_are_refused(tokens_on, proof, wf, started, message):
    if proof == "PROOF":
        proof = tauth.make_proof(TOKEN, "wf-other" if "different" in message else "wf-1", now=1000)
    with pytest.raises(tauth.Unauthorized, match=message):
        tauth.check_proof(proof, wf, started, 300)


def test_wrong_token_is_refused(tokens_on):
    proof = tauth.make_proof("some-other-token-0123456789", "wf-1", now=1000)
    with pytest.raises(tauth.Unauthorized, match="invalid"):
        tauth.check_proof(proof, "wf-1", 1000, 300)


def test_tampered_time_is_refused(tokens_on):
    proof = tauth.make_proof(TOKEN, "wf-1", now=1000)
    proof["ts"] = 5000
    with pytest.raises(tauth.Unauthorized, match="invalid"):
        tauth.check_proof(proof, "wf-1", 5000, 300)


def test_auth_off_lets_everything_through(tokens_off):
    assert tauth.check_proof(None, "wf-1", 1000, 300) == "anonymous"


def test_configured_but_unusable_tokens_fail_closed(monkeypatch):
    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(auth, "_TOKENS", {})
    with pytest.raises(tauth.Unauthorized):
        tauth.check_proof(tauth.make_proof(TOKEN, "wf-1", now=1000), "wf-1", 1000, 300)


async def test_middleware_exposes_bearer_token_only_during_the_request():
    seen = {}

    async def app(scope, receive, send):
        seen["token"] = tauth.caller_token.get()

    mw = tauth.CallerTokenMiddleware(app)
    await mw({"type": "http", "headers": [(b"authorization", b"Bearer abc123")]}, None, None)
    assert seen["token"] == "abc123"
    assert tauth.caller_token.get() is None

    await mw({"type": "http", "headers": [(b"authorization", b"Basic xyz")]}, None, None)
    assert seen["token"] is None


# ---------------------------------------------------------------------------
# 2. Batch setup
# ---------------------------------------------------------------------------
AGENTS = {7: {"id": 7, "name": "Maya"}}
SUITE = [{"title": "Interrupt", "user_goal": "Book a slot", "test_type": "support",
          "seed_turns": ["hi"], "source": "user"}]


@pytest.fixture
def db(monkeypatch):
    calls = {"replace": [], "batch": [], "group": 0, "run": []}
    monkeypatch.setattr(launch, "get_agent", lambda i, *_: AGENTS.get(i))
    monkeypatch.setattr(launch, "get_agent_environment", lambda i, env: {} if i in AGENTS else None)
    monkeypatch.setattr(launch, "get_customer_agent", lambda i: {"id": i, "agent_id": 7} if i == 3 else None)
    monkeypatch.setattr(launch, "default_customer_agent", lambda agent_id, *_: 99)
    monkeypatch.setattr(
        launch, "replace_test_cases", lambda combo, cases, sources: calls["replace"].append(combo)
    )

    def insert_run_batch(request_id, targets, *_):
        calls["batch"].append((request_id, targets))
        return 50, [500 + i for i in range(len(targets))], True

    def insert_run_group(*_):
        calls["group"] += 1
        return 60

    def insert_run(agent_id, group_id, ca_id, **_):
        calls["run"].append((agent_id, group_id, ca_id))
        return 600

    monkeypatch.setattr(launch, "insert_run_batch", insert_run_batch)
    monkeypatch.setattr(launch, "insert_run_group", insert_run_group)
    monkeypatch.setattr(launch, "insert_run", insert_run)
    return calls


def test_http_path_creates_new_rows_and_saves_suite(db):
    batch = launch.create_batch([launch.Target(7, None, SUITE)], ["support"], "g", "k")
    assert batch["group_id"] == 60
    assert batch["runs"] == [{"run_id": 600, "agent_id": 7, "customer_agent_id": None, "environment": "dev"}]
    inp = batch["agent_inputs"][0]
    assert inp["run_id"] == 600 and inp["selected_types"] == ["support"]
    assert inp["scenarios"][0]["title"] == "Interrupt"
    assert db["replace"] == [99] and db["batch"] == []


def test_request_id_path_uses_one_transaction_and_can_skip_saving(db):
    batch = launch.create_batch(
        [launch.Target(7, 3, SUITE)], [], "", "", request_id="temporal:r1", save_suites=False,
    )
    assert db["batch"] == [("temporal:r1", [(7, 3)])]
    assert db["group"] == 0 and db["replace"] == []
    assert batch["group_id"] == 50 and batch["runs"][0]["run_id"] == 500


def test_no_suite_means_generate(db):
    batch = launch.create_batch([launch.Target(7)], ["support"], "", "")
    assert batch["agent_inputs"][0]["scenarios"] is None


@pytest.mark.parametrize("targets, status", [
    ([], 400),
    ([launch.Target(404)], 404),
    ([launch.Target(7, None, ["not a test case"])], 400),
    ([launch.Target(7, 12345, SUITE)], 404),
])
def test_bad_requests_write_no_runs(db, targets, status):
    with pytest.raises(launch.LaunchError) as e:
        launch.create_batch(targets, [], "", "")
    assert e.value.status_code == status
    assert db["run"] == [] and db["batch"] == [] and db["group"] == 0


def test_work_share_splits_the_pool():
    assert launch.work_share(1) == launch.WORK_CONCURRENCY
    assert launch.work_share(100) == max(1, launch.WORK_CONCURRENCY // launch.AGENT_CONCURRENCY)


# ---------------------------------------------------------------------------
# 3. Result summary
# ---------------------------------------------------------------------------
RUN = {"id": 9, "agent_id": 7, "status": "done", "reliability_score": 50.0}
CONVS = {
    1: {"id": 1, "scenario_title": "Greets", "test_type": "support", "verdict": "pass",
        "severity": "low", "explanation": None, "suggested_fix": None, "evidence": None},
    2: {"id": 2, "scenario_title": "Interrupt", "test_type": "support", "verdict": "fail",
        "severity": "high", "explanation": "restarts greeting", "suggested_fix": "x" * 5000,
        "evidence": "turn 3"},
}
SCENARIOS = [{"title": "Greets", "user_goal": "g", "test_type": "support",
              "assigned_fault": "none", "expected_behavior": "e",
              "seed_turns_json": json.dumps(["hi"])}]


def test_summary_has_failures_fixes_and_reusable_suite(monkeypatch):
    monkeypatch.setattr(report, "get_run", lambda i: RUN if i == 9 else None)
    monkeypatch.setattr(report, "get_conversations_for_run", lambda i: [{"id": 1}, {"id": 2}])
    monkeypatch.setattr(report, "build_conversation_payload", lambda cid: CONVS[cid])
    monkeypatch.setattr(report, "get_scenarios_for_run", lambda i: SCENARIOS)
    monkeypatch.setattr(report, "get_agent", lambda i, *_: {"id": i, "kind": "custom"})

    out = report.result_summary(9)
    assert (out["total"], out["passed"], out["failed"]) == (2, 1, 1)
    f = out["failures"][0]
    assert f["scenario"] == "Interrupt" and f["cause"] == "restarts greeting"
    assert len(f["suggested_fix"]) == report.SUMMARY_TEXT_LIMIT + 1  # cut, with an ellipsis
    assert out["suite"] == [{"title": "Greets", "user_goal": "g", "test_type": "support",
                             "assigned_fault": "none", "expected_behavior": "e",
                             "seed_turns": ["hi"]}]
    assert out["simulated"] is False


def test_missing_run(monkeypatch):
    monkeypatch.setattr(report, "get_run", lambda i: None)
    assert report.result_summary(1)["status"] == "error"


# ---------------------------------------------------------------------------
# 4. End to end on a local Temporal server
# ---------------------------------------------------------------------------
@activity.defn(name="create_test_batch")
async def create_test_batch(request: dict) -> dict:
    return {
        "group_id": 50,
        "runs": [{"run_id": 500, "agent_id": request["agent_id"], "customer_agent_id": None}],
        "agent_inputs": [{
            "run_id": 500, "agent_id": request["agent_id"], "selected_types": [],
            "guidance": "", "knowledge": "", "scenarios": request["scenarios"], "work_share": 2,
        }],
        "agent_concurrency": 1,
    }


@activity.defn(name="load_agent")
async def load_agent(agent_id: int, environment: str | None = None) -> dict:
    return {"id": agent_id, "modality": "chat"}


@activity.defn(name="persist_suite")
async def persist_suite(run_id: int, suite: list) -> list:
    return list(range(1, len(suite) + 1))


@activity.defn(name="play_scenario")
async def play_scenario(run_id: int, scenario: dict, agent: dict) -> int:
    return scenario["_id"]


@activity.defn(name="list_conversation_ids")
async def list_conversation_ids(run_id: int) -> list:
    return [1, 2]


@activity.defn(name="judge_conversation_by_id")
async def judge_conversation_by_id(cid: int) -> dict:
    return {}


@activity.defn(name="list_failed_conversation_ids")
async def list_failed_conversation_ids(run_id: int) -> list:
    return [2]


@activity.defn(name="explain_conversation_by_id")
async def explain_conversation_by_id(cid: int) -> dict:
    return {}


@activity.defn(name="finalize_run")
async def finalize_run(run_id: int) -> dict:
    return {"status": "done", "reliability_score": 50.0}


@activity.defn(name="fail_run")
async def fail_run(run_id: int) -> None:
    return None


@activity.defn(name="build_report")
async def build_report(run_id: int) -> dict:
    return {"run_id": run_id, "status": "done", "reliability_score": 50.0, "total": 2,
            "passed": 1, "failed": 1,
            "failures": [{"scenario": "Interrupt", "cause": "c", "suggested_fix": "f"}],
            "suite": [{"title": "Interrupt"}]}


@activity.defn(name="save_report_pdf")
async def save_report_pdf(run_id: int) -> None:
    return None


STUBS = [create_test_batch, load_agent, persist_suite, play_scenario, list_conversation_ids,
         judge_conversation_by_id, list_failed_conversation_ids, explain_conversation_by_id,
         finalize_run, fail_run, build_report, save_report_pdf]


# Not sandboxed: the sandbox would re-import this whole test module (pytest included).
@workflow.defn(sandboxed=False)
class OutsiderWorkflow:
    """Someone else's workflow that tries to start AgentShield as its child, unsigned."""

    @workflow.run
    async def run(self) -> dict:
        return await workflow.execute_child_workflow(
            AgentShieldTestWorkflow.run,
            {"agent_id": 7, "environment": "dev", "scenarios": [{"title": "x"}]},
            id=f"outsider-child-{workflow.info().workflow_id}",
            task_queue=QUEUE,
        )


@pytest.fixture
async def env(monkeypatch):
    monkeypatch.setattr(auth, "_CONFIGURED", True)
    monkeypatch.setattr(auth, "_TOKENS", auth.parse_plain_tokens([TOKEN]))
    e = await WorkflowEnvironment.start_local(dev_server_existing_path=TEMPORAL)

    async def root_start_time(workflow_id, run_id):
        desc = await e.client.get_workflow_handle(workflow_id, run_id=run_id).describe()
        return desc.start_time.timestamp()

    monkeypatch.setattr(tauth, "_root_start_time", root_start_time)
    async with Worker(
        e.client, task_queue=QUEUE,
        workflows=[AgentShieldTestWorkflow, RunGroupWorkflow, AgentTestWorkflow, OutsiderWorkflow],
        activities=[*STUBS, verify_caller],
        interceptors=[AuthWorkerInterceptor()],
    ):
        yield e
    await e.shutdown()


def _client(e, token=None) -> Client:
    cfg = e.client.config()
    cfg["interceptors"] = [AgentShieldAuthInterceptor(token)] if token else []
    return Client(**cfg)


def _request():
    return {"agent_id": 7, "environment": "dev",
            "scenarios": [{"title": "Interrupt", "user_goal": "g"}]}


async def _run(client, wf=AgentShieldTestWorkflow.run, arg=None):
    return await client.execute_workflow(
        wf, *([] if arg is None else [arg]), id=f"t-{uuid.uuid4()}", task_queue=QUEUE,
        execution_timeout=timedelta(seconds=60),
    )


def _cause_type(exc: WorkflowFailureError) -> str | None:
    cause = exc.cause
    while cause is not None:
        if getattr(cause, "type", None):
            return cause.type
        cause = cause.cause
    return None


@needs_temporal
async def test_e2e_signed_caller_gets_failures_and_fixes(env):
    result = await _run(_client(env, TOKEN), arg=_request())
    assert result["status"] == "done"
    assert result["group_id"] == 50 and result["run_id"] == 500
    assert result["failures"][0]["suggested_fix"] == "f"


@needs_temporal
async def test_e2e_children_are_checked_and_pass_with_the_callers_header(env):
    client = _client(env, TOKEN)
    await _run(client, arg=_request())
    # RunGroupWorkflow and AgentTestWorkflow (children) each ran verify_caller and passed.
    for wid in ("agentshield-run-group-50", "agentshield-run-500"):
        events = [e async for e in client.get_workflow_handle(wid).fetch_history_events()]
        names = [e.activity_task_scheduled_event_attributes.activity_type.name
                 for e in events if e.HasField("activity_task_scheduled_event_attributes")]
        assert names[0] == "verify_caller", wid


@needs_temporal
async def test_e2e_incomplete_request_fails_at_once_listing_every_problem(env):
    with pytest.raises(WorkflowFailureError) as e:
        await _run(_client(env, TOKEN), arg={"agent_id": 7, "enviroment": "qa"})
    assert _cause_type(e.value) == "InvalidRequest"
    message = str(e.value.cause)
    for problem in ("unknown field 'enviroment'", "missing 'environment'", "missing what to run"):
        assert problem in message


def test_check_request_names_each_bad_field():
    with pytest.raises(ApplicationError) as e:
        check_request({"agent_id": "7", "environment": "", "tests": "support",
                       "customer_agent_id": 0})
    message = str(e.value)
    for problem in ("'agent_id' must be", "missing 'environment'", "'tests' must be",
                    "'customer_agent_id' must be"):
        assert problem in message
    assert check_request({"agent_id": 7, "environment": "qa", "tests": ["support"]}).environment == "qa"


@needs_temporal
async def test_e2e_unsigned_start_is_refused(env):
    with pytest.raises(WorkflowFailureError) as e:
        await _run(_client(env), arg=_request())
    assert _cause_type(e.value) == "Unauthorized"


@needs_temporal
async def test_e2e_wrong_token_is_refused(env):
    with pytest.raises(WorkflowFailureError) as e:
        await _run(_client(env, "not-the-right-token-012345"), arg=_request())
    assert _cause_type(e.value) == "Unauthorized"


@needs_temporal
async def test_e2e_starting_internal_workflow_directly_is_refused(env):
    """RunGroupWorkflow is protected too, not only the front door."""
    with pytest.raises(WorkflowFailureError) as e:
        await _run(_client(env), wf=RunGroupWorkflow.run, arg={"group_id": 1, "targets": []})
    assert _cause_type(e.value) == "Unauthorized"


@needs_temporal
async def test_e2e_child_of_an_outside_workflow_is_refused(env):
    """Starting AgentShield from your own workflow does not skip the token check."""
    with pytest.raises(WorkflowFailureError) as e:
        await _run(_client(env), wf=OutsiderWorkflow.run)
    assert _cause_type(e.value) == "Unauthorized"


def test_entry_workflow_is_registered_as_agentshield():
    """Outside callers start it by this name; the token check protects it by this name."""
    assert AgentShieldTestWorkflow.__temporal_workflow_definition.name == "agentshield"
    assert "agentshield" in tauth.PROTECTED_WORKFLOWS


@needs_temporal
async def test_e2e_progress_query(env):
    client = _client(env, TOKEN)
    handle = await client.start_workflow(
        AgentShieldTestWorkflow.run, _request(), id=f"t-{uuid.uuid4()}", task_queue=QUEUE,
    )
    await handle.result()
    assert await handle.query(AgentShieldTestWorkflow.progress) == {
        "stage": "done", "group_id": 50, "run_id": 500,
    }
