"""Preparing a test batch: shared by the HTTP API and the Temporal entry workflow.

Before any test runs, a batch is checked and recorded: every agent must exist, each
reviewed suite is cleaned up and saved against its customer-agent combination, and one
run row is created per agent so there is an id to report against. The /runs router used
to do this inline. It now lives here so `AgentShieldTestWorkflow` (through the
`create_test_batch` activity) does exactly the same thing.

Nothing here knows about HTTP or Temporal. Problems are raised as `LaunchError`, which
the router turns into an HTTP error and the activity turns into a non-retryable Temporal
failure. Results are plain dicts, so they cross the activity boundary unchanged and this
module never has to import the workflow classes (which would be a circular import).
"""
from dataclasses import dataclass

from app.config import AGENT_CONCURRENCY, WORK_CONCURRENCY
from app.core.scenarios import normalize_scenarios
from app.db import (
    default_customer_agent,
    get_agent,
    get_customer_agent,
    insert_run,
    insert_run_batch,
    insert_run_group,
    replace_test_cases,
)


class LaunchError(Exception):
    """A request that cannot be launched as given. `status_code` follows HTTP meaning."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class Target:
    """One agent to test and the reviewed suite it was given (may be empty)."""
    agent_id: int
    customer_agent_id: int | None = None
    scenarios: list[dict] | None = None


def normalize_reviewed(scenarios: list[dict]) -> tuple[list[dict], list[str]]:
    """Sanitize a reviewed suite, keeping each case's `source` aligned with its copy."""
    reviewed: list[dict] = []
    sources: list[str] = []
    for raw in scenarios:
        norm = normalize_scenarios([raw])
        if norm:
            reviewed.append(norm[0])
            sources.append(str(raw.get("source") or "ai"))
    return reviewed, sources


def save_reviewed(agent_id: int, customer_agent_id: int | None,
                  reviewed: list[dict], sources: list[str]) -> int:
    """Store the suite against its customer-agent combination; returns that combination id.

    Replaces the stored suite rather than appending, so saving the same suite twice is
    harmless (which a retried activity relies on).
    """
    if customer_agent_id is not None:
        if get_customer_agent(customer_agent_id) is None:
            raise LaunchError(404, f"customer-agent {customer_agent_id} not found")
        combo_id = customer_agent_id
    else:
        # Agent connected ad-hoc, with no customer chosen.
        combo_id = default_customer_agent(agent_id)
    replace_test_cases(combo_id, reviewed, sources)
    return combo_id


def work_share(agent_count: int) -> int:
    """Each run's fair slice of the worker's activity pool.

    Divided by how many children will actually be in flight — that is capped by
    AGENT_CONCURRENCY, so five selected agents still only split the pool three ways.
    Without this the pool is claimed first-come-first-served and whichever child schedules
    first takes every slot, which makes "parallel" agents run one after another.
    """
    concurrent_children = max(1, min(agent_count, AGENT_CONCURRENCY))
    return max(1, WORK_CONCURRENCY // concurrent_children)


def _validate(targets: list[Target]) -> list[tuple[Target, list[dict], list[str]]]:
    """Check every target before anything is written, so a bad one rejects the whole
    request instead of leaving half a batch running."""
    if not targets:
        raise LaunchError(400, "no agents were selected")
    prepared = []
    for t in targets:
        if get_agent(t.agent_id) is None:
            raise LaunchError(404, f"agent {t.agent_id} not found")
        reviewed, sources = normalize_reviewed(t.scenarios or [])
        if t.scenarios and not reviewed:
            raise LaunchError(
                400, f"the submitted test suite for agent {t.agent_id} is empty or invalid"
            )
        prepared.append((t, reviewed, sources))
    return prepared


def create_batch(
    targets: list[Target],
    tests: list[str],
    guidance: str,
    knowledge: str,
    request_id: str | None = None,
    save_suites: bool = True,
) -> dict:
    """Validate, save the reviewed suites, and create the group and its runs.

    Returns::

        {"group_id": int,
         "runs": [{"run_id", "agent_id", "customer_agent_id"}, ...],
         "agent_inputs": [AgentTestInput fields as a dict, ...],
         "agent_concurrency": int}

    With a `request_id` the group and runs are created in one transaction and a repeat
    call with the same id returns the batch already made (see db.insert_run_batch).
    Without one (the HTTP path) each call creates a new batch, as before.

    `save_suites=False` skips saving reviewed suites into the agent's test-case library.
    Saving REPLACES that whole library, which suits the dashboard's review screen but not
    a caller that just wants to run a suite (the run keeps its own frozen copy either way).
    """
    prepared = _validate(targets)
    share = work_share(len(prepared))

    # Persist exactly what is about to run, against its customer-agent combination.
    for t, reviewed, sources in prepared:
        if reviewed and save_suites:
            save_reviewed(t.agent_id, t.customer_agent_id, reviewed, sources)

    if request_id:
        group_id, run_ids, _ = insert_run_batch(
            request_id, [(t.agent_id, t.customer_agent_id) for t, _, _ in prepared]
        )
    else:
        group_id = insert_run_group()
        run_ids = [insert_run(t.agent_id, group_id, t.customer_agent_id) for t, _, _ in prepared]

    runs, agent_inputs = [], []
    for (t, reviewed, _), run_id in zip(prepared, run_ids):
        runs.append({
            "run_id": run_id,
            "agent_id": t.agent_id,
            "customer_agent_id": t.customer_agent_id,
        })
        agent_inputs.append({
            "run_id": run_id,
            "agent_id": t.agent_id,
            "selected_types": list(tests),
            "guidance": guidance,
            "knowledge": knowledge,
            "scenarios": reviewed or None,
            "work_share": share,
        })
    return {
        "group_id": group_id,
        "runs": runs,
        "agent_inputs": agent_inputs,
        # The configured limit is passed in rather than read inside the workflow: a
        # workflow must replay identically, and an env var can change under it.
        "agent_concurrency": AGENT_CONCURRENCY,
    }
