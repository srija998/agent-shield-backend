"""Read ANY platform's call log over its JSON API, using a mapping learned from its data.

The tester gives a base URL, a token and two paths (the call list, one call). AgentShield
fetches a sample, `detect()` works out where everything is with plain rules (no LLM, so no
call data leaves this server while learning), the tester confirms or corrects the result,
and it is saved as the call source's `mapping`. Every platform — Maya included — goes
through exactly this code; there is nothing platform-specific in AgentShield.

Mapping (all paths are dot-paths, e.g. "outcome.started_at"; "" = the value itself):

    {
      "list": {
        "items": "calls",                     # where the array of calls is in the list response
        "id": "call_id",                      # each item's call id
        "fields": {"started_at": "...", ...}  # SUMMARY_FIELDS -> path in the item (or null)
      },
      "call": {
        "turns": "turns",                     # the array of turns in one call
        "speaker": "role", "text": "text",    # in each turn
        "order": "turn_index" | null,         # optional sort key in each turn
        "agent_values": ["agent"],            # speaker values that are the agent
        "ignore_values": ["system"],          # speaker values to skip (prompts, tool output)
        "latency": "latency_ms" | null,       # number, or an object holding the end-to-end time
        "tokens": ["prompt_tokens", ...],     # summed per agent turn
        "fields": {"started_at": "...", ...}, # CALL_FIELDS -> path in the call (or null)
        "collected": null | {"items": "values", "key": "field_key", "value": "value",
                             "status": "status", "attempts": "attempts"}
      }
    }

Only the mapped summary fields ever leave the backend for the call list, so anything
else in a list row (caller phone numbers, staff names) is never passed on.
"""
import re
from urllib.parse import quote

from app.core.call_sources.base import CallSourceError, get_json

SOURCE_FORMAT = "json_api"

SUMMARY_FIELDS = ("started_at", "ended_at", "flow", "flow_version", "transport", "status",
                  "disposition", "language")
CALL_FIELDS = ("started_at", "ended_at", "flow", "flow_version", "direction", "language",
               "transport", "end_status", "disposition")

# Key names that usually hold each fact, best first.
_FIELD_NAMES = {
    "started_at": ["started_at", "start_time", "startedat", "start", "created_at", "createdat", "begin_time"],
    "ended_at": ["ended_at", "end_time", "endedat", "end", "finished_at", "completed_at"],
    "flow": ["flow", "flow_key", "flow_name", "workflow", "workflow_name", "assistant_name", "agent_name"],
    "flow_version": ["flow_version", "flowversion", "version"],
    "direction": ["direction", "call_direction"],
    "language": ["language", "lang", "locale"],
    "transport": ["transport", "channel", "medium"],
    "end_status": ["end_status", "endstatus", "status", "ended_reason", "endedreason", "end_reason"],
    "status": ["end_status", "endstatus", "status", "ended_reason", "endedreason", "end_reason"],
    "disposition": ["disposition", "result", "call_result", "outcome"],
}
_ID_NAMES = ["call_id", "callid", "id", "uuid", "call_uuid", "sid", "conversation_id", "session_id"]
_LIST_NAMES = ["calls", "items", "data", "results", "records", "conversations", "sessions"]
_TEXT_NAMES = ["text", "content", "message", "utterance", "transcript", "body", "said", "speech", "msg"]
_SPEAKER_NAMES = ["role", "speaker", "from", "author", "sender", "participant", "who", "party", "source"]
_ORDER_NAMES = ["turn_index", "index", "seq", "sequence", "order", "position", "idx", "turn"]
_LATENCY_NAMES = ["latency_ms", "latency", "response_time_ms", "responsetimems", "duration_ms"]
_AGENT_WORDS = {"agent", "assistant", "bot", "ai", "model", "voicebot", "virtual_agent"}
_IGNORE_WORDS = {"system", "tool", "function", "tool_calls", "tool_call_result", "developer"}
_CALLER_WORDS = {"user", "caller", "customer", "human", "client", "patient", "contact", "member"}
# Facts about the call are never taken from inside these (the caller's own record).
_IDENTITY_PARENTS = {"user", "caller", "customer", "contact", "patient", "member", "from", "to"}
_COLLECTED_KEY_NAMES = ["field_key", "key", "name", "field", "slot", "variable"]
_COLLECTED_VALUE_NAMES = ["value", "answer", "val", "collected_value"]


def _norm(key: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", str(key).lower())


def get_path(obj, path: str | None):
    """Follow a dot-path through dicts (and numeric list indexes). None if absent."""
    if path is None:
        return None
    if path == "":
        return obj
    for part in path.split("."):
        if isinstance(obj, dict):
            obj = obj.get(part)
        elif isinstance(obj, list) and part.isdigit() and int(part) < len(obj):
            obj = obj[int(part)]
        else:
            return None
    return obj


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else str(key)


def _walk(obj, prefix: str = "", depth: int = 0, max_depth: int = 4):
    """(path, value, parent_keys) for every dict entry, not descending into lists."""
    if depth > max_depth or not isinstance(obj, dict):
        return
    for k, v in obj.items():
        path = _join(prefix, k)
        yield path, v
        if isinstance(v, dict):
            yield from _walk(v, path, depth + 1, max_depth)


def _lists_of_dicts(obj) -> list[tuple[str, list[dict]]]:
    found = []
    if isinstance(obj, list):
        found.append(("", [x for x in obj if isinstance(x, dict)]))
    for path, v in _walk(obj):
        if isinstance(v, list) and v and sum(isinstance(x, dict) for x in v) >= max(1, len(v) // 2):
            found.append((path, [x for x in v if isinstance(x, dict)]))
    return [(p, items) for p, items in found if items]


def _rank(name: str, names: list[str]) -> int | None:
    n = _norm(name)
    return names.index(n) if n in names else None


def _pick_key(items: list[dict], names: list[str], want=lambda v: True, min_share=0.5) -> str | None:
    """Best top-level key of these dicts by name rank, present (and wanted) in enough items."""
    best = None
    keys = {k for it in items for k in it}
    for k in keys:
        r = _rank(k, names)
        if r is None:
            continue
        share = sum(1 for it in items if k in it and want(it[k])) / len(items)
        if share >= min_share and (best is None or r < best[0]):
            best = (r, k)
    return best[1] if best else None


def _scalar(v) -> bool:
    return isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip() != ""


def _find_fields(obj, wanted: tuple[str, ...], skip_paths: set[str]) -> dict[str, str | None]:
    """For each wanted fact, the best scalar path in `obj` (by key name, then shallowest)."""
    scalars = []
    for path, v in _walk(obj, max_depth=3):
        parts = path.split(".")
        if any(path == s or path.startswith(s + ".") for s in skip_paths if s):
            continue
        if any(_norm(p) in _IDENTITY_PARENTS for p in parts[:-1]):
            continue
        if _scalar(v):
            scalars.append((path, parts[-1], len(parts)))
    out: dict[str, str | None] = {}
    used: set[str] = set()
    for field in wanted:
        best = None
        for path, key, depth in scalars:
            if path in used:
                continue
            r = _rank(key, _FIELD_NAMES[field])
            if r is not None and (best is None or (r, depth) < best[0]):
                best = ((r, depth), path)
        out[field] = best[1] if best else None
        if best:
            used.add(best[1])
    return out


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def detect_list(payload) -> tuple[dict | None, list[str]]:
    """The 'list' half of a mapping from a call-list response, plus warnings."""
    best = None
    for path, items in _lists_of_dicts(payload):
        id_key = _pick_key(items, _ID_NAMES, _scalar, 0.8)
        if not id_key:
            continue
        name_bonus = 0 if _rank(path.split(".")[-1], _LIST_NAMES) is not None or path == "" else 1
        score = (name_bonus, path.count("."), -len(items))
        if best is None or score < best[0]:
            best = (score, path, id_key, items)
    if not best:
        return None, ["couldn't find a list of calls with an id in the list response"]
    _, path, id_key, items = best
    fields = _find_fields(items[0], SUMMARY_FIELDS, {id_key})
    return {"items": path, "id": id_key, "fields": fields}, []


def _turn_candidates(call) -> list[tuple[float, str, str, str]]:
    out = []
    for path, items in _lists_of_dicts(call):
        text_key = _pick_key(items, _TEXT_NAMES, lambda v: isinstance(v, str), 0.5)
        if not text_key:
            continue
        speaker_key = None
        for k in sorted({k for it in items for k in it if k != text_key},
                        key=lambda k: (_rank(k, _SPEAKER_NAMES) is None, _rank(k, _SPEAKER_NAMES) or 0)):
            values = [it.get(k) for it in items if isinstance(it.get(k), str)]
            if len(values) >= 0.6 * len(items) and 1 <= len(set(values)) <= 6:
                if _rank(k, _SPEAKER_NAMES) is not None or len(set(values)) >= 2:
                    speaker_key = k
                    break
        if not speaker_key:
            continue
        score = len(items) * (2 if _rank(path.split(".")[-1] or "", ["turns", "messages", "transcript", "utterances", "conversation"]) is not None else 1)
        out.append((score, path, speaker_key, text_key))
    return sorted(out, reverse=True)


def detect_call(call, agent_words: set[str] | None = None) -> tuple[dict | None, list[str], list[str]]:
    """The 'call' half of a mapping from one call, plus warnings and the speaker values."""
    warnings: list[str] = []
    candidates = _turn_candidates(call)
    if not candidates:
        return None, ["couldn't find the conversation turns (a list with a speaker and text) in this call"], []
    _, turns_path, speaker, text = candidates[0]
    turns = [t for t in (get_path(call, turns_path) or []) if isinstance(t, dict)]
    values = list(dict.fromkeys(str(t.get(speaker)) for t in turns if t.get(speaker) is not None))
    extra = {w.lower() for w in (agent_words or set())}
    agent_values = [v for v in values if _norm(v) in _AGENT_WORDS or v.lower() in extra]
    ignore_values = [v for v in values if _norm(v) in _IGNORE_WORDS]
    if not agent_values:
        first = next((v for v in values if v not in ignore_values and _norm(v) not in _CALLER_WORDS), None)
        if first:
            agent_values = [first]
            warnings.append(f"guessed that speaker '{first}' is the agent — please confirm")
        else:
            warnings.append("couldn't tell which speaker is the agent — please choose")

    order = _pick_key(turns, _ORDER_NAMES, lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), 0.8)
    latency = _pick_key(turns, _LATENCY_NAMES, lambda v: isinstance(v, (int, float, dict)), 0.3)
    keys = {k for t in turns for k in t}
    if {"prompt_tokens", "completion_tokens"} <= keys:
        tokens = ["prompt_tokens", "completion_tokens"]
    else:
        tokens = [k for k in ("total_tokens", "tokens") if k in keys][:1]

    collected = None
    for path, items in _lists_of_dicts(call):
        if path == turns_path:
            continue
        key = _pick_key(items, _COLLECTED_KEY_NAMES, lambda v: isinstance(v, str), 0.8)
        value = _pick_key(items, _COLLECTED_VALUE_NAMES, lambda v: True, 0.5)
        if key and value and key != value:
            collected = {
                "items": path, "key": key, "value": value,
                "status": _pick_key(items, ["status", "state"], _scalar, 0.3),
                "attempts": _pick_key(items, ["attempts", "tries", "attempt_count", "retries"], lambda v: isinstance(v, int), 0.3),
            }
            break

    skip = {turns_path} | ({collected["items"]} if collected else set())
    fields = _find_fields(call, CALL_FIELDS, skip)
    mapping = {
        "turns": turns_path, "speaker": speaker, "text": text, "order": order,
        "agent_values": agent_values, "ignore_values": ignore_values,
        "latency": latency, "tokens": tokens, "fields": fields, "collected": collected,
    }
    return mapping, warnings, values


def validate_mapping(m: dict) -> dict:
    """Raise CallSourceError(400) unless the mapping has everything reading needs."""
    if not isinstance(m, dict) or not isinstance(m.get("list"), dict) or not isinstance(m.get("call"), dict):
        raise CallSourceError("the call format isn't set up yet — detect it first", 400)
    lst, call = m["list"], m["call"]
    if lst.get("items") is None or not lst.get("id"):
        raise CallSourceError("the mapping needs where the calls are in the list and their id", 400)
    if call.get("turns") is None or not call.get("speaker") or not call.get("text"):
        raise CallSourceError("the mapping needs the turns, the speaker and the text", 400)
    if not call.get("agent_values"):
        raise CallSourceError("choose which speaker is the agent", 400)
    return m


def validate_paths(list_path: str, call_path: str) -> tuple[str, str]:
    """Both are paths on the base URL (no other host), and the call path holds {id}."""
    lp, cp = (list_path or "").strip(), (call_path or "").strip()
    for label, p in (("list", lp), ("call", cp)):
        if not p.startswith("/") or "://" in p or ".." in p or p.startswith("//"):
            raise CallSourceError(f"the {label} path must start with / and stay on the base URL", 400)
    if "{id}" not in cp:
        raise CallSourceError("the call path must contain {id} where the call id goes", 400)
    return lp, cp


# ---------------------------------------------------------------------------
# Reading with a mapping
# ---------------------------------------------------------------------------
def _str(v) -> str | None:
    return None if v is None or isinstance(v, (dict, list)) else str(v)


def _list_path(source: dict, limit: int) -> str:
    return str(source["list_path"]).replace("{limit}", str(limit))


def _split(path: str) -> tuple[str, dict | None]:
    """'/x?limit=5&a=b' -> ('/x', {...}) so httpx encodes the query itself."""
    if "?" not in path:
        return path, None
    base, _, query = path.partition("?")
    params = {}
    for pair in query.split("&"):
        if pair:
            k, _, v = pair.partition("=")
            params[k] = v
    return base, params


def rows_from_list(payload, mapping: dict) -> list[dict]:
    items = get_path(payload, mapping["list"]["items"])
    if not isinstance(items, list):
        where = mapping["list"]["items"] or "the top level"
        raise CallSourceError(
            f"couldn't find the list of calls at '{where}' in the response — check the list path "
            "or detect the format again", 502,
        )
    return [r for r in items if isinstance(r, dict)]


def summarize(row: dict, mapping: dict) -> dict | None:
    """One list row -> ONLY the mapped summary fields. None without an id."""
    lst = mapping["list"]
    call_id = get_path(row, lst["id"])
    if not _scalar(call_id):
        return None
    fields = lst.get("fields") or {}
    return {"id": str(call_id), **{f: _str(get_path(row, fields.get(f))) for f in SUMMARY_FIELDS}}


async def fetch_list(source: dict, limit: int):
    path, params = _split(_list_path(source, limit))
    return await get_json(source, path, params)


async def list_calls(source: dict, limit: int) -> list[dict]:
    mapping = validate_mapping(source["mapping"])
    rows = rows_from_list(await fetch_list(source, limit), mapping)
    return [s for s in (summarize(r, mapping) for r in rows[:limit]) if s]


async def get_call(source: dict, call_id: str) -> dict:
    path = str(source["call_path"]).replace("{id}", quote(call_id, safe=""))
    base, params = _split(path)
    payload = await get_json(source, base, params)
    if not isinstance(payload, dict):
        raise CallSourceError(f"call {call_id[:8]} didn't come back as a JSON object", 502)
    return payload


def _latency(value) -> tuple[int | None, dict | None]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(value), None
    if isinstance(value, dict):
        nums = {k: v for k, v in value.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        pick = next((nums[k] for k in nums if "end_to_end" in k.lower() or "total" in k.lower()), None)
        if pick is None and nums:
            pick = max(nums.values())
        return (round(pick) if pick is not None else None), value
    return None, None


def normalize(raw: dict, call_id: str, mapping: dict) -> dict:
    """One call -> the normalized call shape (app.core.call_sources), using the mapping."""
    m = mapping["call"]
    agent_values = {str(v) for v in m.get("agent_values") or []}
    ignore_values = {str(v) for v in m.get("ignore_values") or []}
    turns_in = [t for t in (get_path(raw, m["turns"]) or []) if isinstance(t, dict)]
    if m.get("order"):
        turns_in.sort(key=lambda t: get_path(t, m["order"]) if isinstance(get_path(t, m["order"]), (int, float)) else 0)

    consumed = {m["speaker"].split(".")[0], m["text"].split(".")[0]}
    if m.get("order"):
        consumed.add(m["order"].split(".")[0])
    turns = []
    for t in turns_in:
        speaker = get_path(t, m["speaker"])
        if speaker is not None and str(speaker) in ignore_values:
            continue
        text = get_path(t, m["text"])
        text = text.strip() if isinstance(text, str) else ""
        is_agent = speaker is not None and str(speaker) in agent_values
        if not text and not is_agent:
            continue
        trace = None
        if is_agent:
            trace = {k: v for k, v in t.items() if k not in consumed}
            if m.get("latency"):
                ms, breakdown = _latency(get_path(t, m["latency"]))
                trace.pop(m["latency"].split(".")[0], None)
                if ms is not None:
                    trace["latency_ms"] = ms
                if breakdown is not None:
                    trace["latency_breakdown_ms"] = breakdown
            tokens = sum(
                v for v in (get_path(t, p) for p in m.get("tokens") or [])
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            )
            if tokens:
                trace["tokens"] = int(tokens)
        turns.append({"role": "agent" if is_agent else "caller", "text": text, "trace": trace})

    fields = []
    c = m.get("collected")
    if c and c.get("items") is not None:
        for v in get_path(raw, c["items"]) or []:
            if not isinstance(v, dict) or not get_path(v, c["key"]):
                continue
            value = get_path(v, c["value"])
            attempts = get_path(v, c.get("attempts")) if c.get("attempts") else None
            fields.append({
                "key": str(get_path(v, c["key"])),
                "value": "" if value is None else (value if isinstance(value, str) else str(value)),
                "status": _str(get_path(v, c.get("status"))) if c.get("status") else None,
                "attempts": attempts if isinstance(attempts, int) else None,
            })

    f = m.get("fields") or {}
    outcome = {k: _str(get_path(raw, f.get(k))) for k in ("end_status", "disposition")}
    return {
        "id": str(call_id),
        **{k: _str(get_path(raw, f.get(k))) for k in
           ("started_at", "ended_at", "flow", "flow_version", "direction", "language", "transport")},
        "outcome": {k: v for k, v in outcome.items() if v},
        "turns": turns,
        "fields": fields,
    }
