"""Temporal worker entry point — the process that actually executes workflow code.

Run it from backend/ with:
    .venv/bin/python -m app.temporal.worker

It needs a Temporal server to poll:
    temporal server start-dev          # gRPC on :7233, Web UI on http://localhost:8233

The worker is a SEPARATE process from FastAPI on purpose. FastAPI serves requests and
knows nothing about Temporal; the worker owns execution. Every activity in
app.core.activities is registered here, and the workflows in app.temporal.workflows
orchestrate them. FastAPI starts RunGroupWorkflow / CallAnalysisWorkflow; outside callers
such as Maya's self-healing loop start AgentShieldTestWorkflow. Every protected workflow
first has its caller's API token checked (app.temporal.auth).

Sync vs async activities is the load-bearing detail. Activities whose bodies block on
psycopg are plain `def`, and Temporal dispatches those to `activity_executor` — a thread
pool — so a slow query never stalls the event loop that is polling Temporal and driving
the awaitable LLM/HTTP activities. Had those been written `async def`, every query would
have blocked the loop instead.
"""
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor

from temporalio.worker import Worker

from app.config import (
    AGENT_CONCURRENCY,
    TEMPORAL_ADDRESS,
    TEMPORAL_NAMESPACE,
    TEMPORAL_TASK_QUEUE,
    WORK_CONCURRENCY,
    WORKFLOW_TASK_CONCURRENCY,
)
from app.temporal.client import get_client
from app.temporal.health import (
    ConcurrencyProbeWorkflow,
    HealthWorkflow,
    NonRetryableProbeWorkflow,
    RetryProbeWorkflow,
    always_fails_with_value_error,
    flaky_external_call,
    ping,
    slow_probe,
    thread_probe,
)
from app.temporal.policies import ALL_ACTIVITIES, options_for
from app.temporal.auth import AuthWorkerInterceptor
from app.temporal.workflows import (
    AgentShieldTestWorkflow,
    AgentTestWorkflow,
    CallAnalysisWorkflow,
    RunGroupWorkflow,
)

from app.logging_config import configure_logging

log = logging.getLogger(__name__)

# The health check's own activities, kept apart from the real ones so it is obvious which
# are disposable wiring checks.
HEALTH_ACTIVITIES = [
    ping, thread_probe, flaky_external_call, always_fails_with_value_error, slow_probe,
]


def _check_policies() -> None:
    """Fail at startup if any registered activity has no timeout/retry policy.

    Better here than at runtime: a missing policy means Temporal's defaults, which for a
    paid LLM call is no timeout and unlimited retries.
    """
    missing = []
    for fn in ALL_ACTIVITIES:
        try:
            options_for(fn)
        except KeyError:
            missing.append(fn.__name__)
    if missing:
        raise RuntimeError(
            "activities registered with no timeout/retry policy: " + ", ".join(missing)
        )


def _describe(activities: list) -> tuple[list[str], list[str]]:
    """Split registered activities into (async, sync) by their Temporal definition."""
    async_names, sync_names = [], []
    for fn in activities:
        defn = getattr(fn, "__temporal_activity_definition", None)
        name = defn.name if defn is not None else fn.__name__
        (async_names if getattr(defn, "is_async", True) else sync_names).append(name)
    return async_names, sync_names


async def main() -> None:
    _check_policies()

    client = await get_client()
    log.info("connected to %s (namespace=%s)", TEMPORAL_ADDRESS, TEMPORAL_NAMESPACE)

    activities = [*ALL_ACTIVITIES, *HEALTH_ACTIVITIES]
    async_names, sync_names = _describe(activities)

    # Threads for the synchronous (psycopg-bound) activities. Sized to WORK_CONCURRENCY
    # so the thread pool can never become the narrower bottleneck.
    activity_executor = ThreadPoolExecutor(
        max_workers=WORK_CONCURRENCY, thread_name_prefix="activity"
    )

    # Product workflows first, then the disposable wiring/policy probes.
    workflows = [AgentShieldTestWorkflow, RunGroupWorkflow, AgentTestWorkflow, CallAnalysisWorkflow]
    probe_workflows = [
        HealthWorkflow, RetryProbeWorkflow, NonRetryableProbeWorkflow,
        ConcurrencyProbeWorkflow,
    ]

    worker = Worker(
        client,
        task_queue=TEMPORAL_TASK_QUEUE,
        workflows=[*workflows, *probe_workflows],
        activities=activities,
        # THE limit that bounds real load. Every workflow on this worker draws activity
        # slots from this one pool, so N concurrent agent tests share it rather than each
        # getting their own window onto the LLM and the agents under test. As a worker
        # setting it is a genuinely global ceiling, unlike the in-process asyncio semaphore
        # it replaces, which only ever bounded a single uvicorn process.
        max_concurrent_activities=WORK_CONCURRENCY,
        # Workflow *decisions*, not agent tests. Set generously and on purpose: a workflow
        # waiting on an activity holds no slot here, so a small value would throttle
        # scheduling without capping any work — starving concurrency instead of bounding
        # it. Independent agent-test workflows must be free to interleave here.
        max_concurrent_workflow_tasks=WORKFLOW_TASK_CONCURRENCY,
        activity_executor=activity_executor,
        # Checks the caller's API token before any protected workflow runs
        # (app.temporal.auth). Uses the same API_TOKENS / API_TOKEN_HASHES as the API.
        interceptors=[AuthWorkerInterceptor()],
    )

    log.info(
        "workflows: %s  |  probes: %s",
        ", ".join(w.__name__ for w in workflows),
        ", ".join(w.__name__ for w in probe_workflows),
    )
    log.info("registered %d activities", len(activities))
    log.info("  async (event loop): %s", ", ".join(sorted(async_names)))
    log.info("  sync  (thread pool): %s", ", ".join(sorted(sync_names)))
    log.info(
        "concurrency: %d activities (global load ceiling), %d workflow tasks "
        "(scheduling headroom), %d agents per batch (set by the caller, enforced in the "
        "workflow)",
        WORK_CONCURRENCY, WORKFLOW_TASK_CONCURRENCY, AGENT_CONCURRENCY,
    )
    log.info("polling task queue %r — Ctrl-C to stop", TEMPORAL_TASK_QUEUE)
    await worker.run()


if __name__ == "__main__":
    configure_logging()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("stopped")
