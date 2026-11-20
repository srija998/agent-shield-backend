"""app.core.call_sources.json_api — one generic reader for every platform's call log.

Format detection is checked on differently shaped platforms (none of which AgentShield
has code for), and reading uses only the learned mapping. HTTP is mocked.
"""
import httpx
import pytest

from app.core.call_sources import CallSourceError, base, json_api, valid_call_id

# --- Platform A: nested call facts, collected fields, latency object, "agent"/"caller" ----
A_LIST = {"count": 1, "calls": [{
    "call_id": "dbf25f6f-077a-4636-8321-fb9688f44bac",
    "started_at": "2026-11-20T05:02:54Z", "ended_at": "2026-11-20T05:05:37Z",
    "language": "en-US", "flow_key": "rescheduling", "from_number": "+15550001111",
    "started_by_label": "Some Person - CMC", "flow_version": 12, "transport": "twilio",
    "end_status": "Completed", "disposition": "Booked",
}]}
A_CALL = {
    "outcome": {"started_at": "2026-11-20T05:02:54Z", "ended_at": "2026-11-20T05:05:37Z",
                "end_status": "Completed"},
    "snapshot": {"flow": "rescheduling", "flow_version": 12, "direction": "outbound",
                 "language": "en-US", "transport": "twilio",
                 "user": {"user_id": "u-1", "external_ref": "EXT-99", "language": "es"}},
    "turns": [
        {"turn_index": 1, "role": "caller", "text": "yes this is me"},
        {"turn_index": 0, "role": "agent", "text": "Hi, this is the clinic.",
         "decision": {"event": "greet"},
         "latency_ms": {"tool_ms": 10, "end_to_end_ms": 812.6},
         "prompt_tokens": 100, "completion_tokens": 20},
        {"turn_index": 2, "role": "caller", "text": "   "},
    ],
    "values": [{"field_key": "dob", "value": "1985-03-09", "status": "confirmed", "attempts": 2}],
}

# --- Platform B: wrapped list, camelCase, transcript under another key, a system prompt --
B_LIST = {"data": [{"id": "c-100200", "startedAt": "2026-11-20T06:00:00Z", "status": "ended",
                    "customer": {"number": "+15559998888"}}]}
B_CALL = {
    "id": "c-100200", "startedAt": "2026-11-20T06:00:00Z", "endedAt": "2026-11-20T06:02:00Z",
    "endedReason": "customer-ended-call", "customer": {"number": "+15559998888", "name": "Pat"},
    "artifact": {"messages": [
        {"role": "system", "message": "You are a scheduling assistant..."},
        {"role": "bot", "message": "Hello, how can I help?", "secondsFromStart": 0.4},
        {"role": "user", "message": "I need to move my visit"},
        {"role": "bot", "message": "Sure, to which day?"},
    ]},
}

# --- Platform C: bare list, speaker labels that aren't standard words --------------------
C_LIST = [{"uuid": "abc-123456", "start_time": "2026-11-20T07:00:00Z"}]
C_CALL = {"transcript": [
    {"speaker": "ana", "utterance": "Good morning, this is Ana from support."},
    {"speaker": "customer", "utterance": "Hi, my order is late."},
]}


def _mapping(list_payload, call_payload, agent_words=None):
    lm, lw = json_api.detect_list(list_payload)
    cm, cw, values = json_api.detect_call(call_payload, agent_words)
    return {"list": lm, "call": cm}, lw + cw, values


def test_detects_platform_a():
    m, warnings, values = _mapping(A_LIST, A_CALL)
    assert warnings == [] and values == ["caller", "agent"]
    assert m["list"] == {"items": "calls", "id": "call_id", "fields": {
        "started_at": "started_at", "ended_at": "ended_at", "flow": "flow_key",
        "flow_version": "flow_version", "transport": "transport", "status": "end_status",
        "disposition": "disposition", "language": "language"}}
    c = m["call"]
    assert (c["turns"], c["speaker"], c["text"], c["order"]) == ("turns", "role", "text", "turn_index")
    assert c["agent_values"] == ["agent"] and c["ignore_values"] == []
    assert c["latency"] == "latency_ms" and c["tokens"] == ["prompt_tokens", "completion_tokens"]
    assert c["fields"]["flow"] == "snapshot.flow" and c["fields"]["end_status"] == "outcome.end_status"
    # The caller's own record is never used for call facts.
    assert c["fields"]["language"] == "snapshot.language"
    assert c["collected"] == {"items": "values", "key": "field_key", "value": "value",
                              "status": "status", "attempts": "attempts"}


def test_detects_platform_b_with_a_wrapped_list_and_a_system_prompt():
    m, warnings, values = _mapping(B_LIST, B_CALL)
    assert warnings == []
    assert m["list"]["items"] == "data" and m["list"]["id"] == "id"
    assert m["list"]["fields"]["started_at"] == "startedAt"
    c = m["call"]
    assert (c["turns"], c["speaker"], c["text"]) == ("artifact.messages", "role", "message")
    assert c["agent_values"] == ["bot"] and c["ignore_values"] == ["system"]
    assert c["fields"]["started_at"] == "startedAt" and c["fields"]["end_status"] == "endedReason"
    assert "customer" not in repr(c["fields"])


def test_platform_c_uses_the_agent_name_or_flags_a_guess():
    m, warnings, _ = _mapping(C_LIST, C_CALL, {"Ana"})
    assert m["list"] == {"items": "", "id": "uuid", "fields": {**{f: None for f in json_api.SUMMARY_FIELDS}, "started_at": "start_time"}}
    assert m["call"]["agent_values"] == ["ana"] and warnings == []
    _, warnings, _ = _mapping(C_LIST, C_CALL)
    assert any("guessed that speaker 'ana' is the agent" in w for w in warnings)


def test_nothing_detectable():
    assert json_api.detect_list({"ok": True})[0] is None
    assert json_api.detect_call({"hello": "world"})[0] is None


def test_summaries_carry_only_mapped_fields():
    m, _, _ = _mapping(A_LIST, A_CALL)
    s = json_api.summarize(A_LIST["calls"][0], m)
    assert s["id"] == A_LIST["calls"][0]["call_id"] and s["flow_version"] == "12"
    assert "+15550001111" not in repr(s) and "Some Person" not in repr(s)
    m, _, _ = _mapping(B_LIST, B_CALL)
    assert "+15559998888" not in repr(json_api.summarize(B_LIST["data"][0], m))


def test_normalize_platform_a():
    m, _, _ = _mapping(A_LIST, A_CALL)
    call = json_api.normalize(A_CALL, "dbf25f6f", m)
    assert call["flow"] == "rescheduling" and call["direction"] == "outbound"
    assert call["outcome"] == {"end_status": "Completed"}
    assert [t["role"] for t in call["turns"]] == ["agent", "caller"]   # sorted; blank dropped
    trace = call["turns"][0]["trace"]
    assert trace["latency_ms"] == 813 and trace["latency_breakdown_ms"]["tool_ms"] == 10
    assert trace["tokens"] == 120 and "text" not in trace and "role" not in trace
    assert call["fields"] == [{"key": "dob", "value": "1985-03-09", "status": "confirmed", "attempts": 2}]
    assert "EXT-99" not in repr(call) and "u-1" not in repr(call)


def test_normalize_platform_b_skips_system_turns():
    m, _, _ = _mapping(B_LIST, B_CALL)
    call = json_api.normalize(B_CALL, "c-100200", m)
    assert [(t["role"], t["text"]) for t in call["turns"]] == [
        ("agent", "Hello, how can I help?"), ("caller", "I need to move my visit"),
        ("agent", "Sure, to which day?")]
    assert call["outcome"] == {"end_status": "customer-ended-call"}
    assert "Pat" not in repr(call) and "+15559998888" not in repr(call)


@pytest.mark.parametrize("mapping,match", [
    (None, "isn't set up"),
    ({"list": {"items": None, "id": "id"}, "call": {}}, "where the calls are"),
    ({"list": {"items": "", "id": "id"}, "call": {"turns": "t", "speaker": "s"}}, "turns, the speaker and the text"),
    ({"list": {"items": "", "id": "id"}, "call": {"turns": "t", "speaker": "s", "text": "x", "agent_values": []}}, "which speaker is the agent"),
])
def test_validate_mapping(mapping, match):
    with pytest.raises(CallSourceError, match=match):
        json_api.validate_mapping(mapping)


@pytest.mark.parametrize("lp,cp,match", [
    ("calls", "/calls/{id}", "start with /"),
    ("/calls", "https://evil.test/{id}", "start with /"),
    ("/calls", "/calls/../admin/{id}", "start with /"),
    ("/calls", "/calls/x", "must contain {id}"),
])
def test_validate_paths(lp, cp, match):
    with pytest.raises(CallSourceError, match=match):
        json_api.validate_paths(lp, cp)


# --- HTTP ------------------------------------------------------------------------------
@pytest.fixture
def http(monkeypatch):
    state = {"handler": None, "requests": []}

    def _handler(request):
        state["requests"].append(request)
        return state["handler"](request)

    real = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(base.httpx, "AsyncClient", fake_client)
    return state


def _source(list_payload, call_payload, **over):
    m, _, _ = _mapping(list_payload, call_payload)
    return {"base_url": "https://voice.example.test", "token": "tok-123",
            "list_path": "/v1/calls?limit={limit}&order=desc", "call_path": "/v1/calls/{id}/full",
            "mapping": m, **over}


async def test_list_and_get_follow_the_paths(http):
    src = _source(B_LIST, B_CALL)
    http["handler"] = lambda r: httpx.Response(200, json=B_LIST if r.url.path == "/v1/calls" else B_CALL)
    calls = await json_api.list_calls(src, 20)
    assert [c["id"] for c in calls] == ["c-100200"]
    req = http["requests"][0]
    assert req.url.path == "/v1/calls" and dict(req.url.params) == {"limit": "20", "order": "desc"}
    assert req.headers["Authorization"] == "Bearer tok-123"
    raw = await json_api.get_call(src, "c-100200")
    assert http["requests"][1].url.path == "/v1/calls/c-100200/full" and raw["id"] == "c-100200"


async def test_list_path_that_does_not_hold_calls(http):
    src = _source(B_LIST, B_CALL)
    http["handler"] = lambda r: httpx.Response(200, json={"hello": "world"})
    with pytest.raises(CallSourceError, match="couldn't find the list of calls at 'data'"):
        await json_api.list_calls(src, 5)


@pytest.mark.parametrize("status,expected_status,match", [
    (401, 400, "refused the token"), (403, 400, "refused the token"),
    (404, 404, "not found"), (500, 502, "HTTP 500"),
])
async def test_http_errors_become_clear_messages(http, status, expected_status, match):
    http["handler"] = lambda r: httpx.Response(status, json={})
    with pytest.raises(CallSourceError, match=match) as e:
        await json_api.get_call(_source(B_LIST, B_CALL), "c-100200")
    assert e.value.status == expected_status and "tok-123" not in e.value.message


async def test_missing_token_is_refused_without_a_request(http):
    http["handler"] = lambda r: httpx.Response(200, json=[])
    with pytest.raises(CallSourceError, match="no token"):
        await json_api.list_calls(_source(B_LIST, B_CALL, token=""), 5)
    assert http["requests"] == []


async def test_unreachable_source(http):
    def fail(request):
        raise httpx.ConnectError("nope", request=request)

    http["handler"] = fail
    with pytest.raises(CallSourceError, match="could not reach"):
        await json_api.list_calls(_source(B_LIST, B_CALL), 5)


def test_call_id_validation():
    assert valid_call_id("dbf25f6f-077a-4636-8321-fb9688f44bac")
    assert valid_call_id("CA1234567890abcdef") and valid_call_id("call_01:x")
    for bad in ["", "ab", "../admin", "a b c", "a/b/c", "x" * 129, "a..b"]:
        assert not valid_call_id(bad)


@pytest.mark.parametrize("body,expected", [
    ({"detail": "limit must be <= 50"}, "HTTP 400 for /v1/calls: limit must be <= 50 — check the path, its query parameters and any extra headers"),
    ({"detail": [{"loc": ["query", "limit"], "msg": "Input should be less than or equal to 50"}]},
     "HTTP 400 for /v1/calls: limit: Input should be less than or equal to 50"),
    ({"error": {"message": "unknown parameter 'order'"}}, "HTTP 400 for /v1/calls: unknown parameter 'order'"),
    ({"calls": []}, "HTTP 400 for /v1/calls — check the path"),
])
async def test_platform_error_reason_is_shown(http, body, expected):
    http["handler"] = lambda r: httpx.Response(400, json=body)
    with pytest.raises(CallSourceError) as e:
        await json_api.list_calls(_source(B_LIST, B_CALL), 5)
    assert expected in e.value.message and "tok-123" not in e.value.message


async def test_extra_headers_are_sent_and_cannot_replace_the_token(http):
    http["handler"] = lambda r: httpx.Response(200, json=B_LIST)
    src = _source(B_LIST, B_CALL, headers={"X-Tenant": "acme", "X-API-Key": "k-1"})
    await json_api.list_calls(src, 5)
    h = http["requests"][0].headers
    assert h["X-Tenant"] == "acme" and h["X-API-Key"] == "k-1"
    assert h["Authorization"] == "Bearer tok-123"


def test_clean_headers():
    from app.core.call_sources import clean_headers, public_headers

    saved = {"X-Tenant": "acme", "X-API-Key": "secret-key-value-1234"}
    # Empty value keeps the saved one; a header left out is removed.
    assert clean_headers({"x-tenant": "", "X-API-Key": ""}, saved) == {
        "x-tenant": "acme", "X-API-Key": "secret-key-value-1234"}
    assert clean_headers({"X-Tenant": "beta"}, saved) == {"X-Tenant": "beta"}
    for bad, match in [({"Authorization": "x"}, "set by AgentShield"), ({"Bad Name": "x"}, "valid header name"),
                       ({"X-New": ""}, "give the X-New header a value"), ({"X-A": "a\nb"}, "isn't valid")]:
        with pytest.raises(CallSourceError, match=match):
            clean_headers(bad, saved)
    pub = public_headers(saved)
    assert pub[0] == {"name": "X-Tenant", "value": "acme", "secret": False, "hint": ""}
    assert pub[1] == {"name": "X-API-Key", "value": None, "secret": True, "hint": "1234"}
