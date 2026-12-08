"""A run's report as a PDF: the same data the UI shows (app.core.report.report_payload),
laid out for reading, printing and keeping in S3.

Sections: run details, score and totals, results by test type, performance, every failure
with its cause and suggested fix, then each conversation: its evaluation (verdict,
severity, the Judge's scores and evidence) and transcript.
"""
from html import escape
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

_STYLES = getSampleStyleSheet()
_H1, _H2, _H3, _BODY = (_STYLES[n] for n in ("Title", "Heading2", "Heading3", "BodyText"))
_SMALL = ParagraphStyle("small", parent=_BODY, fontSize=8, textColor=colors.grey)
_BOLD = ParagraphStyle("bold", parent=_BODY, fontName="Helvetica-Bold", spaceBefore=2 * mm)
_TURN = ParagraphStyle("turn", parent=_BODY, fontSize=9, leftIndent=4 * mm)
_FAIL = colors.HexColor("#c0392b")
_PASS = colors.HexColor("#1e8449")
_GRID = TableStyle([
    ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
])


def _p(text, style=_BODY) -> Paragraph:
    """A paragraph of plain text: escaped for reportlab's markup, line breaks kept."""
    return Paragraph(escape(str(text), quote=False).replace("\n", "<br/>"), style)


def _field(label: str, text, style=_BODY) -> Paragraph:
    """'Label: text' with the label in bold; text escaped like _p."""
    return Paragraph(f"<b>{label}:</b> " + escape(str(text or "—"), quote=False).replace("\n", "<br/>"), style)


def _when(ts: str | None) -> str:
    """'2026-11-25T11:12:10.23+00:00' -> '2026-11-25 11:12 UTC' (stored times are UTC)."""
    return f"{ts[:16].replace('T', ' ')} UTC" if ts else "—"


def _table(rows: list[list], widths: list[float]) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(_GRID)
    return table


def _verdict(conv: dict) -> str:
    return (conv.get("verdict") or "not judged").upper()


def _scores_text(scores: dict | None) -> str | None:
    """The Judge's sub-scores as one line, e.g. 'accuracy 0.8 · safety 1.0'; unset ones
    are left out. None when there is nothing to show."""
    if not scores:
        return None
    parts = []
    for name, value in scores.items():
        if value is None or value == "":
            continue
        label = "failure category" if name == "fail_category" else name.replace("_", " ")
        parts.append(f"{label} {value}")
    return " · ".join(parts) or None


def _evaluation(conv: dict) -> list:
    """Every call's evaluation, passed or failed: verdict, severity, the Judge's scores
    and the evidence behind the verdict (a failure's cause and fix are also listed
    under Failures)."""
    rows = [("Verdict", _verdict(conv)), ("Severity", conv.get("severity")),
            ("Scores", _scores_text(conv.get("scores"))), ("Evidence", conv.get("evidence"))]
    if conv.get("verdict") == "fail":
        rows += [("Cause", conv.get("explanation")), ("Suggested fix", conv.get("suggested_fix"))]
    return [_field(label, text) for label, text in rows if text]


def build_report_pdf(report: dict, agent_name: str) -> bytes:
    """The PDF for one run. `report` is report_payload(run)."""
    run = report["run"]
    breakdown = report.get("breakdown") or {}
    conversations = report.get("conversations") or []
    failures = [c for c in conversations if c.get("verdict") == "fail"]

    story = [_p(f"AgentShield report — {agent_name}", _H1)]
    notes = []
    if report.get("simulated"):
        notes.append("Dry run: an LLM played the agent, so these results are a prediction.")
    if report.get("imported"):
        notes.append("Analysis of recorded real calls (personal details hidden).")
    story += [_p(n, _SMALL) for n in notes]

    score = report.get("reliability_score")
    story += [
        _table([
            ["Run", "Environment", "Status", "Started", "Finished"],
            [str(run["id"]), report.get("environment") or "dev", run.get("status") or "—",
             _when(run.get("started_at")), _when(run.get("finished_at"))],
        ], [20 * mm, 30 * mm, 25 * mm, 45 * mm, 45 * mm]),
        Spacer(1, 4 * mm),
        _p(f"Reliability score: {'—' if score is None else f'{score:.1f}'}", _H2),
        _p(f"{breakdown.get('total_scenarios', len(conversations))} tests · "
           f"{breakdown.get('passed', 0)} passed · {breakdown.get('failed', len(failures))} failed"),
    ]

    by_type = breakdown.get("by_test_type") or {}
    if by_type:
        story += [_p("Results by test type", _H2), _table(
            [["Test type", "Passed", "Failed"]]
            + [[t, str(v.get("pass", 0)), str(v.get("fail", 0))] for t, v in by_type.items()],
            [80 * mm, 30 * mm, 30 * mm],
        )]

    perf = breakdown.get("performance") or {}
    if perf:
        story += [_p("Performance", _H2), _p(
            f"{perf.get('agent_turns', 0)} agent turns · average reply "
            f"{perf.get('avg_latency_ms', 0)} ms (slowest {perf.get('max_latency_ms', 0)} ms) · "
            f"{perf.get('total_tokens', 0)} tokens · about ${perf.get('est_cost_usd', 0)}"
        )]

    story.append(_p(f"Failures ({len(failures)})", _H2))
    if not failures:
        story.append(_p("No test failed."))
    for conv in failures:
        story.append(KeepTogether([
            _p(conv.get("scenario_title") or f"Test {conv['id']}", _H3),
            _field("Test type", conv.get("test_type")),
            _field("Severity", conv.get("severity")),
            _field("Cause", conv.get("explanation")),
            _field("Suggested fix", conv.get("suggested_fix")),
            _field("Evidence", conv.get("evidence")),
            Spacer(1, 3 * mm),
        ]))

    story.append(_p("Conversations", _H2))
    for conv in conversations:
        verdict = _verdict(conv)
        color = _FAIL if verdict == "FAIL" else _PASS if verdict == "PASS" else colors.grey
        title = escape(conv.get("scenario_title") or f"Test {conv['id']}", quote=False)
        story += [
            Paragraph(f'{title} <font color="#{color.hexval()[2:]}">[{verdict}]</font>', _H3),
            _field("Goal", conv.get("user_goal")),
            _field("Expected", conv.get("expected_behavior")),
            _p("Evaluation", _BOLD),
            *_evaluation(conv),
            _p("Transcript", _BOLD),
        ]
        for m in conv.get("messages") or []:
            who = "Tester" if m.get("role") == "tester" else "Agent"
            story.append(_field(who, m.get("content"), _TURN))
        story.append(Spacer(1, 3 * mm))

    buf = BytesIO()
    SimpleDocTemplate(
        buf, pagesize=A4, title=f"AgentShield report — run {run['id']}",
        leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
    ).build(story)
    return buf.getvalue()
