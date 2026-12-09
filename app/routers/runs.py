"""/runs API — launch crash-test runs (one agent or many in parallel) and poll them.

Execution belongs to Temporal. These endpoints do three things and stop: validate the
request, write the run rows so the client immediately has ids to poll, and submit one
RunGroupWorkflow. They never wait for a run — progress is read back from PostgreSQL by
GET /runs/group/{id}, which is why none of this is visible to the frontend.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from app.config import TEMPORAL_TASK_QUEUE
from app.core.activities import prepare_scenarios
from app.core.launch import (
    LaunchError,
    Target,
    agent_in,
    create_batch,
    normalize_reviewed,
    save_reviewed,
)
from app.access import current_tenant
from app.environment import current_environment
from app.core import storage
from app.core.report import report_payload, report_pdf, store_report_pdf
from app.temporal.client import get_client
from app.temporal.workflows import AgentTestInput, RunGroupInput, RunGroupWorkflow
from app.db import (
    get_run,
    get_runs_for_group,
    run_counts,
    run_group_exists,
    update_run,
)

log = logging.getLogger(__name__)

router = APIRouter(prefix="/runs", tags=["runs"])


class GenerateScenarios(BaseModel):
    agent_id: int
    tests: list[str] = []
    guidance: str = ""   # optional user domain focus / edge cases
    knowledge: str = ""  # optional uploaded agent docs (authoritative ground truth)
    # The suite currently held for this agent, if any — only meaningful on a Regenerate
    # (title/user_goal is enough). Steers generation toward topics/variations not
    # already represented, and any exact-title repeat is dropped regardless. Empty for
    # a first-time Generate.
    existing: list[dict] = []


class GenerateOne(BaseModel):
    agent_id: int
    description: str = ""       # optional detail about the test case the user wants
    test_type: str = "support"
    assigned_fault: str = "none"


class CreateRun(GenerateScenarios):
    # The user-reviewed, finalized test suite. When present it is executed verbatim and
    # NO scenarios are generated. Empty => generate (original single-shot behaviour).
    scenarios: list[dict] = []
    # Which customer-agent combination this run belongs to. Omitted for an agent connected
    # ad-hoc, which then falls back to that agent's "Unassigned" customer context.
    customer_agent_id: int | None = None


class RunTarget(BaseModel):
    """One agent to crash-test in a batch, with its own reviewed suite.

    Each selected agent carries its own test cases, because a suite belongs to a
    customer-agent combination rather than to the batch.
    """
    agent_id: int
    customer_agent_id: int | None = None
    scenarios: list[dict] = []


class CreateRunGroup(BaseModel):
    targets: list[RunTarget]
    tests: list[str] = []
    guidance: str = ""
    knowledge: str = ""


def _group_workflow_id(group_id: int) -> str:
    """The Temporal workflow id for a batch. Derived from group_id, so re-submitting the
    same batch cannot start a second copy of it."""
    return f"agentshield-run-group-{group_id}"


def _http(e: LaunchError) -> HTTPException:
    return HTTPException(status_code=e.status_code, detail=e.detail)


def _agent(agent_id: int, env: str, tenant: int | None) -> dict:
    """The caller's tenant's agent as set up in this environment (404 / 409 otherwise)."""
    try:
        return agent_in(agent_id, env, tenant)
    except LaunchError as e:
        raise _http(e) from e


@router.post("/test-cases")
def save_test_cases(
    body: CreateRun, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    """Save the reviewed suite without running it. Same storage path as POST /runs."""
    _agent(body.agent_id, env, tenant)
    reviewed, sources = normalize_reviewed(body.scenarios)
    if not reviewed:
        raise HTTPException(status_code=400, detail="the submitted test suite is empty or invalid")
    try:
        combo_id = save_reviewed(body.agent_id, body.customer_agent_id, reviewed, sources, env)
    except LaunchError as e:
        raise _http(e) from e
    return {"customer_agent_id": combo_id, "saved": len(reviewed), "environment": env}


@router.post("/scenarios")
async def generate_run_scenarios(
    body: GenerateScenarios, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    """Stage 1 — generate the test suite for review. Executes nothing, persists nothing."""
    agent = _agent(body.agent_id, env, tenant)
    scenarios = await prepare_scenarios(
        dict(agent), body.tests, body.guidance, body.knowledge, body.existing or None,
    )
    return {"scenarios": scenarios}


@router.post("/scenarios/one")
async def generate_one_scenario(
    body: GenerateOne, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    """Generate a SINGLE test case from the user's description, for the Add Test Case dialog.

    Reuses the same generation pipeline as the full suite — the description becomes the
    guidance — then returns the one case that best matches the requested category.
    """
    agent = _agent(body.agent_id, env, tenant)

    scenarios = await prepare_scenarios(dict(agent), [body.test_type], body.description, "")
    if not scenarios:
        raise HTTPException(status_code=502, detail="could not generate a test case")

    match = next((s for s in scenarios if s.get("test_type") == body.test_type), scenarios[0])
    # Honour the fault the user picked in the dialog.
    if body.assigned_fault and body.assigned_fault != "none":
        match = {**match, "assigned_fault": body.assigned_fault}
    return {"scenario": match}


async def _launch_group(
    targets: list[RunTarget], tests: list[str], guidance: str, knowledge: str, env: str,
    tenant: int | None = None,
) -> dict:
    """Validate + persist every target, insert one run each, then submit the workflow.

    The checking and the database writes live in app.core.launch.create_batch, shared
    with AgentShieldTestWorkflow, so both entry points prepare a batch identically. All
    validation happens before any run row is inserted, so a bad target rejects the whole
    request instead of leaving half a batch running.

    Submission is fire-and-forget by design: `start_workflow` returns as soon as Temporal
    has durably recorded the workflow, so the HTTP response is not held for the length of
    a run. From that moment Temporal owns execution — the run survives this process being
    restarted, which the old asyncio background task did not. The caller's API token goes
    along with it (app.temporal.auth), and the worker checks it again before running.
    """
    try:
        batch = create_batch(
            [Target(t.agent_id, t.customer_agent_id, t.scenarios) for t in targets],
            tests, guidance, knowledge, environment=env, tenant_id=tenant,
        )
    except LaunchError as e:
        raise _http(e) from e

    group_id = batch["group_id"]
    try:
        client = await get_client()
        await client.start_workflow(
            RunGroupWorkflow.run,
            RunGroupInput(
                group_id=group_id,
                targets=[AgentTestInput(**inp) for inp in batch["agent_inputs"]],
                agent_concurrency=batch["agent_concurrency"],
            ),
            id=_group_workflow_id(group_id),
            task_queue=TEMPORAL_TASK_QUEUE,
        )
    except Exception as e:
        # The rows exist but nothing will ever execute them, so mark them errored rather
        # than leaving the client polling a batch that is permanently stuck in "running".
        for entry in batch["runs"]:
            update_run(entry["run_id"], status="error", finished=True)
        raise HTTPException(
            status_code=503,
            detail=(
                "could not reach the Temporal server, so the run was not started "
                f"({type(e).__name__}). Start it with: temporal server start-dev"
            ),
        ) from e

    return {"group_id": group_id, "runs": batch["runs"], "environment": env}


@router.post("/group")
async def create_run_group(
    body: CreateRunGroup, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    """Crash-test every selected agent in parallel — one run each, one group over them."""
    return await _launch_group(body.targets, body.tests, body.guidance, body.knowledge, env, tenant)


@router.post("")
async def create_run(
    body: CreateRun, env: str = Depends(current_environment),
    tenant: int | None = Depends(current_tenant),
) -> dict:
    """Single-agent run. A batch of one, so both paths share the same execution code."""
    target = RunTarget(
        agent_id=body.agent_id,
        customer_agent_id=body.customer_agent_id,
        scenarios=body.scenarios,
    )
    result = await _launch_group([target], body.tests, body.guidance, body.knowledge, env, tenant)
    return {"run_id": result["runs"][0]["run_id"], "group_id": result["group_id"],
            "environment": env}


# NOTE: the /group routes must stay above GET /{run_id} — FastAPI matches in declaration
# order, so "group" would otherwise be parsed as a run id.
@router.get("/group/{group_id}")
def get_run_group_status(group_id: int) -> dict:
    """Batch poll target: one entry per agent, plus the aggregate the dashboard waits on."""
    if not run_group_exists(group_id):
        raise HTTPException(status_code=404, detail=f"run group {group_id} not found")

    runs = [dict(r) for r in get_runs_for_group(group_id)]
    entries = [{
        "run_id": r["id"],
        "agent_id": r["agent_id"],
        "agent_name": r.get("agent_name"),
        "customer_name": r.get("customer_name"),
        "customer_agent_id": r.get("customer_agent_id"),
        "environment": r.get("environment"),
        "status": r["status"],
        "reliability_score": r["reliability_score"],
        "counts": run_counts(r["id"]),
    } for r in runs]

    # The batch is done when no run is still in flight; individual failures stay visible
    # per agent rather than failing the whole batch.
    finished = [e for e in entries if e["status"] in ("done", "error")]
    status = "done" if entries and len(finished) == len(entries) else "running"
    return {
        "group_id": group_id,
        "environment": runs[0].get("environment") if runs else None,
        "status": status,
        "total": len(entries),
        "finished": len(finished),
        "errored": sum(1 for e in entries if e["status"] == "error"),
        "runs": entries,
    }


@router.get("/group/{group_id}/report")
def get_group_report(group_id: int) -> dict:
    """Every agent's full report in one response, in the order the batch was launched."""
    if not run_group_exists(group_id):
        raise HTTPException(status_code=404, detail=f"run group {group_id} not found")

    reports = []
    for r in get_runs_for_group(group_id):
        r = dict(r)
        payload = report_payload(r)
        payload["agent_id"] = r["agent_id"]
        payload["agent_name"] = r.get("agent_name")
        payload["customer_name"] = r.get("customer_name")
        payload["customer_agent_id"] = r.get("customer_agent_id")
        reports.append(payload)
    return {"group_id": group_id, "reports": reports}


@router.get("/demo/report")
def get_demo_report() -> dict:
    """Static, always-available sample report (demo insurance — no DB, no OpenAI)."""
    from app.demo_report import DEMO_REPORT

    return DEMO_REPORT


@router.get("/{run_id}")
def get_run_status(run_id: int) -> dict:
    """Dashboard poll target: status + reliability score (Phase 3) + progress counts."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return {
        "run_id": run_id,
        "environment": run.get("environment"),
        "status": run["status"],
        "reliability_score": run["reliability_score"],
        "counts": run_counts(run_id),
    }


@router.get("/{run_id}/report")
def get_report(run_id: int) -> dict:
    """One agent's report. The group endpoint returns the same shape, once per agent."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return report_payload(dict(run))


@router.get("/{run_id}/report.pdf")
def get_report_pdf(run_id: int) -> Response:
    """The run's report as a PDF: the one saved in object storage when the run finished,
    or — when none was saved (storage off, or the upload failed) — the same PDF built
    now from the stored results, and then saved to storage too when it is on (a failed
    upload is logged; the download still works). 409 while the run is still going."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    run = dict(run)
    key = run.get("report_pdf_key")
    pdf = storage.download_report(key) if key and storage.enabled() else None
    if pdf is None:
        if not run.get("finished_at"):
            raise HTTPException(
                status_code=409, detail=f"run {run_id} is still running — its report is ready when it finishes"
            )
        pdf = report_pdf(run)
        if storage.enabled():
            try:
                store_report_pdf(run, pdf)
            except Exception as e:  # storage trouble must not cost the user the download
                log.warning("could not save the PDF report of run %s: %s", run_id, e)
    return Response(
        content=pdf, media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="agentshield-run-{run_id}.pdf"'},
    )
