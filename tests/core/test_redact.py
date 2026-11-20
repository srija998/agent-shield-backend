"""app.core.redact — patient details are hidden before a real call is judged or stored.

Uses the real Presidio + spaCy en_core_web_sm (installed from requirements.txt), because
name detection IS the thing under test; everything else is plain regex.
"""
from datetime import date

import pytest

from app.core import redact
from app.core.redact import RedactionUnavailable, date_variants, redact_call


def _call(turns, fields=None, outcome=None):
    return {
        "id": "dbf25f6f-077a", "started_at": "2026-11-20T05:02:54Z", "ended_at": None,
        "flow": "maya_rescheduling", "flow_version": "12", "direction": "outbound",
        "language": "en-US", "transport": "twilio", "outcome": outcome or {},
        "turns": [{"role": r, "text": t, "trace": tr} for r, t, tr in turns],
        "fields": fields or [],
    }


def _texts(out):
    return [t["text"] for t in out["turns"]]


def test_names_hidden_consistently_and_agent_name_kept():
    out = redact_call(_call([
        ("agent", "Hi, this is Maya. Am I speaking with Maria Gonzalez?", {}),
        ("tester", "yes this is maria, and my son Daniel Ortiz is here", None),
        ("agent", "Thanks Maria. And Daniel can join.", {}),
    ]), {"Maya"})
    texts = _texts(out)
    assert "Maya" in texts[0]
    assert "Maria" not in " ".join(texts) and "maria" not in " ".join(texts)
    assert "Daniel" not in " ".join(texts)
    assert "[PERSON]" in texts[0] and "[PERSON]" in texts[1] and "[PERSON]" in texts[2]
    assert "[PERSON_2]" in texts[1] and "[PERSON_2]" in texts[2]
    assert out["people_hidden"] == 2


def test_collected_dob_hidden_in_spoken_and_written_forms():
    fields = [{"key": "dob", "value": "1985-03-09", "status": "confirmed", "attempts": 2}]
    out = redact_call(_call([
        ("tester", "it's march ninth nineteen eighty-five", None),
        ("tester", "I said March 9th, 1985", None),
        ("tester", "03/09/1985", None),
    ], fields))
    assert _texts(out) == ["it's [DOB]", "I said [DOB]", "[DOB]"]
    assert out["fields"][0]["value"] == "[DOB]"
    assert out["fields"][0]["status"] == "confirmed" and out["fields"][0]["attempts"] == 2


def test_patterns_phone_email_ids_and_dates_with_a_year():
    out = redact_call(_call([
        ("tester", "call (810) 555-0142 or mail me at pat@example.com", None),
        ("tester", "member number AB1234567, born July 4 1990", None),
        ("tester", "it's eight one zero five five five zero one four two", None),
    ]))
    t = _texts(out)
    assert t[0] == "call [PHONE] or mail me at [EMAIL]"
    assert "[ID]" in t[1] and "[DATE]" in t[1] and "1990" not in t[1]
    assert "[ID]" in t[2] and "eight one zero" not in t[2]


def test_ordinary_time_words_are_not_hidden():
    out = redact_call(_call([
        ("agent", "We can move it to the end of the week, maybe tomorrow at 3 pm.", {}),
        ("tester", "Friday works, I have 2 kids.", None),
    ]))
    assert _texts(out) == [
        "We can move it to the end of the week, maybe tomorrow at 3 pm.",
        "Friday works, I have 2 kids.",
    ]


def test_traces_hide_known_values_but_keep_timestamps_and_ids():
    fields = [{"key": "patient_name", "value": "Maria Gonzalez", "status": "confirmed", "attempts": 1}]
    trace = {
        "at": "2026-11-20T05:02:54.297318+00:00",
        "decision": {"event": "confirm", "reason": "caller Maria Gonzalez confirmed, phone 810-555-0142"},
        "turn_ref": "a1b2c3d4e5f6-778899",
        "latency_ms": 812,
    }
    out = redact_call(_call([("agent", "Thanks.", trace)], fields))
    tr = out["turns"][0]["trace"]
    assert tr["at"] == trace["at"]
    assert tr["turn_ref"] == trace["turn_ref"]
    assert tr["latency_ms"] == 812
    assert "Maria" not in tr["decision"]["reason"] and "[PERSON]" in tr["decision"]["reason"]
    assert "[PHONE]" in tr["decision"]["reason"]


def test_non_sensitive_fields_kept():
    fields = [
        {"key": "wants_callback", "value": "yes", "status": "confirmed", "attempts": 1},
        {"key": "preferred_day", "value": "Friday", "status": "confirmed", "attempts": 1},
        {"key": "member_id", "value": "778812345", "status": "confirmed", "attempts": 1},
    ]
    out = redact_call(_call([("tester", "Friday please", None)], fields))
    assert [f["value"] for f in out["fields"]] == ["yes", "Friday", "[ID]"]


def test_extra_allow_words_are_kept():
    out = redact_call(
        _call([("agent", "Hi, Valley Clinic calling for Maria about her visit.", {})]),
        {"Valley", "Clinic"},
    )
    assert _texts(out) == ["Hi, Valley Clinic calling for [PERSON] about her visit."]


def test_fail_closed_when_presidio_unavailable(monkeypatch):
    def boom():
        raise RedactionUnavailable("Presidio missing")

    monkeypatch.setattr(redact, "_engine", boom)
    with pytest.raises(RedactionUnavailable):
        redact_call(_call([("tester", "hi I'm Maria", None)]))


def test_date_variants_cover_common_spoken_forms():
    v = {s.lower() for s in date_variants(date(1985, 3, 9))}
    for expected in ["march ninth, nineteen eighty-five", "march 9th, 1985", "03/09/1985",
                     "march ninth", "nineteen eighty five", "1985-03-09"]:
        assert expected in v
    v2003 = {s.lower() for s in date_variants(date(2003, 12, 21))}
    assert "december twenty-first, two thousand three" in v2003
