"""GET /runs/{run_id}/report.pdf — the stored PDF when there is one, otherwise the same
PDF built on demand from the run's stored results (storage off, or the upload failed).

Isolated FastAPI app; app.db / storage calls monkeypatched.
"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import runs as runs_router

FINISHED = {
    "id": 7, "agent_id": 83, "status": "done", "started_at": "2026-12-08T10:00:00+00:00",
    "finished_at": "2026-12-08T10:05:00+00:00", "reliability_score": 0.5,
    "breakdown_json": None, "environment": "dev", "source": None, "report_pdf_key": None,
}


@pytest.fixture
def state(monkeypatch):
    s = {"run": dict(FINISHED), "storage": False, "stored": None, "built": [], "saved": [], "upload_fails": False}
    monkeypatch.setattr(runs_router, "get_run", lambda rid: s["run"] if rid == 7 else None)
    monkeypatch.setattr(runs_router.storage, "enabled", lambda: s["storage"])
    monkeypatch.setattr(runs_router.storage, "download_report", lambda key: s["stored"])

    def build(run):
        s["built"].append(run["id"])
        return b"%PDF-built"

    def store(run, pdf):
        if s["upload_fails"]:
            raise ConnectionError("bucket down")
        s["saved"].append((run["id"], pdf))
        return "bucket/dev/agent-shield/reports/run-7.pdf"

    monkeypatch.setattr(runs_router, "report_pdf", build)
    monkeypatch.setattr(runs_router, "store_report_pdf", store)
    return s


@pytest.fixture
def client(state):
    app = FastAPI()
    app.include_router(runs_router.router)
    return TestClient(app)


def test_stored_pdf_is_served_as_before(client, state):
    state.update(storage=True, stored=b"%PDF-stored")
    state["run"]["report_pdf_key"] = "bucket/dev/agent-shield/reports/run-7.pdf"
    res = client.get("/runs/7/report.pdf")
    assert res.status_code == 200 and res.content == b"%PDF-stored"
    assert state["built"] == []


def test_without_storage_the_pdf_is_built_on_demand(client, state):
    res = client.get("/runs/7/report.pdf")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert 'filename="agentshield-run-7.pdf"' in res.headers["content-disposition"]
    assert res.content == b"%PDF-built"
    assert state["built"] == [7]
    assert state["saved"] == []  # storage off: nothing to save to


def test_failed_upload_or_unreadable_file_falls_back_to_building(client, state):
    state.update(storage=True, stored=None)
    state["run"]["report_pdf_key"] = "bucket/dev/agent-shield/reports/run-7.pdf"
    res = client.get("/runs/7/report.pdf")
    assert res.status_code == 200 and res.content == b"%PDF-built"


def test_a_pdf_built_on_download_is_saved_to_storage(client, state):
    state.update(storage=True)
    assert client.get("/runs/7/report.pdf").status_code == 200
    assert state["saved"] == [(7, b"%PDF-built")]


def test_storage_failure_still_downloads(client, state):
    state.update(storage=True, upload_fails=True)
    res = client.get("/runs/7/report.pdf")
    assert res.status_code == 200 and res.content == b"%PDF-built"


def test_run_still_going_is_409(client, state):
    state["run"].update(status="running", finished_at=None)
    assert client.get("/runs/7/report.pdf").status_code == 409
    assert state["built"] == []


def test_missing_run_is_404(client, state):
    assert client.get("/runs/999/report.pdf").status_code == 404


def test_real_builder_produces_a_pdf(client, state, monkeypatch):
    from app.core import report

    monkeypatch.setattr(runs_router, "report_pdf", report.report_pdf)
    monkeypatch.setattr(report, "get_agent", lambda aid, *_: {"id": aid, "name": "Maya"})
    monkeypatch.setattr(report, "report_payload", lambda run: {
        "run": {k: run[k] for k in ("id", "agent_id", "status", "started_at", "finished_at")},
        "reliability_score": 0.5, "breakdown": None, "conversations": [], "simulated": False,
        "environment": "dev", "imported": False, "pdf_saved": False,
    })
    res = client.get("/runs/7/report.pdf")
    assert res.status_code == 200 and res.content.startswith(b"%PDF")
