"""Deterministic checks on a REAL recorded call — facts the Judge must not miss.

A long real call is easy for an LLM judge to grade on its early, well-handled turns and
miss what went wrong at the end. These checks run in code, need no model, and work on any
platform's call (they only use the transcript and the generic shape of the trace):

  * repeated_request  the caller asked for the same thing 3+ times — they would not repeat
                      a request the agent had handled, so the agent ignored it / looped.
  * stuck_decision    the agent made the identical decision (same step + event + reason in
                      its own trace) 3+ turns in a row — it was going round in circles.

`repeated_request` fails the call (see app.core.judge); `stuck_decision` is reported as
supporting evidence (answering several different questions at the same step is normal).
"""
import json
import re

# Caller requests repeated this many times = the agent did not handle them.
REPEAT_THRESHOLD = 3
# The agent's identical decision this many turns in a row = stuck.
STUCK_THRESHOLD = 3
# Two caller turns ask "the same thing" when this share of the shorter one's content
# words appear in the other (overlap coefficient), and it has at least MIN_WORDS of them.
SAME_REQUEST_OVERLAP = 0.8
MIN_WORDS = 2

_STOPWORDS = set("""
a an the and or but so if then than to of in on at for from by with about as into is are was
were be been being am i i'm i'd i'll me my mine you your yours we us our it its this that
these those there here what which who whom when where why how can could would should will
shall may might must do does did done have has had having just actually really please okay
ok yes yeah yep no nope not um uh oh hmm well like so maybe sure right also again still
said say saying tell told want wanna wants need needs get got going go know think one any
some anything something thing things now then very much more little bit
""".split())
_STEP_KEYS = ("step_id", "step", "node_id", "node", "state", "current_step")
_EVENT_KEYS = ("event", "action", "intent")
_REASON_KEYS = ("reason", "decision_reason", "why")


def _words(text: str) -> set[str]:
    tokens = re.findall(r"[a-z][a-z']+", (text or "").lower())
    return {t for t in tokens if t not in _STOPWORDS and not t.startswith("[")}


def _find(trace, keys: tuple[str, ...], depth: int = 0):
    """First scalar value under any of these key names (breadth-first, shallow first)."""
    if not isinstance(trace, dict) or depth > 4:
        return None
    for k in keys:
        v = trace.get(k)
        if isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip():
            return str(v)
    for k, v in trace.items():
        if k in ("latency_breakdown_ms",):
            continue
        if isinstance(v, dict):
            found = _find(v, keys, depth + 1)
            if found is not None:
                return found
    return None


def _trace(m: dict) -> dict:
    t = m.get("trace")
    if t is None and m.get("trace_json"):
        try:
            t = json.loads(m["trace_json"])
        except (TypeError, ValueError):
            t = None
    return t if isinstance(t, dict) else {}


def turn_signal(m: dict) -> dict:
    """The step / event / reason an agent turn's trace reports (whatever its layout)."""
    t = _trace(m)
    return {"step": _find(t, _STEP_KEYS), "event": _find(t, _EVENT_KEYS), "reason": _find(t, _REASON_KEYS)}


def repeated_requests(msgs: list[dict]) -> list[dict]:
    """Groups of caller turns asking the same thing, largest first (only groups >= threshold)."""
    caller = [(m["turn_index"], m.get("content") or "", _words(m.get("content") or ""))
              for m in msgs if m.get("role") != "agent"]
    caller = [c for c in caller if len(c[2]) >= MIN_WORDS]
    groups: list[list[tuple[int, str, set]]] = []
    for turn in caller:
        for g in groups:
            core = g[0][2]
            overlap = len(core & turn[2]) / min(len(core), len(turn[2]))
            if overlap >= SAME_REQUEST_OVERLAP:
                g.append(turn)
                break
        else:
            groups.append([turn])
    out = []
    for g in sorted(groups, key=len, reverse=True):
        if len(g) >= REPEAT_THRESHOLD:
            out.append({
                "count": len(g),
                "turns": [t[0] for t in g],
                "example": " ".join(g[-1][1].split())[:160],
            })
    return out


def _same_request(a: set[str], b: set[str]) -> bool:
    if len(a) < MIN_WORDS or len(b) < MIN_WORDS:
        return False
    return len(a & b) / min(len(a), len(b)) >= SAME_REQUEST_OVERLAP


def stuck_decisions(msgs: list[dict]) -> list[dict]:
    """Runs of consecutive agent turns with the identical step + event + reason WHILE the
    caller keeps saying the same thing. (The same decision while the caller asks different
    questions — answering a run of questions at one step — is normal, not stuck.)"""
    runs = [r for r in _identical_runs(msgs) if _caller_repeats_within(msgs, r["turns"])]
    return sorted(runs, key=lambda r: r["count"], reverse=True)


def _caller_repeats_within(msgs: list[dict], agent_turns: list[int]) -> bool:
    lo, hi = min(agent_turns), max(agent_turns)
    said = [_words(m.get("content") or "") for m in msgs
            if m.get("role") != "agent" and lo - 1 <= m["turn_index"] <= hi]
    return any(_same_request(a, b) for i, a in enumerate(said) for b in said[i + 1:])


def _identical_runs(msgs: list[dict]) -> list[dict]:
    runs, current, last = [], [], None
    for m in msgs:
        if m.get("role") != "agent":
            continue
        sig = turn_signal(m)
        key = (sig["step"], sig["event"], sig["reason"]) if sig["reason"] else None
        if key is not None and key == last:
            current.append(m["turn_index"])
        else:
            if len(current) >= STUCK_THRESHOLD:
                runs.append({"count": len(current), "turns": current, "step": last[0], "event": last[1], "reason": last[2]})
            current = [m["turn_index"]] if key is not None else []
        last = key
    if len(current) >= STUCK_THRESHOLD and last:
        runs.append({"count": len(current), "turns": current, "step": last[0], "event": last[1], "reason": last[2]})
    return runs


def check_call(msgs: list[dict]) -> dict:
    """All deterministic findings for one real call. `problems` are verdict-deciding."""
    repeats = repeated_requests(msgs)
    stuck = stuck_decisions(msgs)
    problems, notes = [], []
    for r in repeats:
        problems.append(
            f"The caller asked for the same thing {r['count']} times (turns "
            f"{', '.join(map(str, r['turns']))}), e.g. \"{r['example']}\" — the agent did not "
            "act on the request and kept the call going in a loop."
        )
    for s in stuck:
        notes.append(
            f"The agent made the identical decision {s['count']} turns in a row (turns "
            f"{', '.join(map(str, s['turns']))}): step '{s['step']}', event '{s['event']}', "
            f"reason '{s['reason']}'."
        )
    return {"repeats": repeats, "stuck": stuck, "problems": problems, "notes": notes,
            "worst_repeat": max((r["count"] for r in repeats), default=0)}


def compact_trace(msgs: list[dict], max_chars: int) -> str:
    """One short line per agent turn — step, event, reason, latency — for the WHOLE call.

    Real calls are long; a truncated JSON dump of the trace shows only the first few turns,
    which is exactly where problems usually aren't. If even this is too long, the middle
    is dropped and the start and the end (where calls go wrong) are kept.
    """
    lines = []
    for m in msgs:
        if m.get("role") != "agent":
            continue
        sig = turn_signal(m)
        t = _trace(m)
        parts = [f"[turn {m['turn_index']}]"]
        for label, value in (("step", sig["step"]), ("event", sig["event"]), ("reason", sig["reason"])):
            if value:
                parts.append(f"{label}={value}")
        if isinstance(t.get("latency_ms"), (int, float)):
            parts.append(f"latency={int(t['latency_ms'])}ms")
        lines.append(" ".join(parts))
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    head: list[str] = []
    tail: list[str] = []
    budget = max_chars - 40
    # Keep the last ~2/3 of the budget for the end of the call, the rest for the start.
    tail_budget, used = budget * 2 // 3, 0
    for line in reversed(lines):
        if used + len(line) + 1 > tail_budget:
            break
        tail.insert(0, line)
        used += len(line) + 1
    used = 0
    for line in lines[: len(lines) - len(tail)]:
        if used + len(line) + 1 > budget - tail_budget:
            break
        head.append(line)
        used += len(line) + 1
    return "\n".join(head + [f"... ({len(lines) - len(head) - len(tail)} turns omitted) ..."] + tail)
