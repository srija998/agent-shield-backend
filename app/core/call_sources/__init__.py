"""Call sources — where an agent's recorded real calls live, and how to read them.

A call source is a per-agent connection saved from the UI (`call_sources` table): a base
URL, a token, the paths of the call list and of one call, and a field mapping learned from
that platform's own JSON (see json_api). One generic reader serves every platform; there
is no platform-specific code. Redaction, import and judging only ever see the normalized
shape below.

Normalized call (what json_api.normalize() returns):

    {
      "id": str,                       # the source system's call id
      "started_at": str | None, "ended_at": str | None,
      "flow": str | None, "flow_version": str | None,
      "direction": str | None, "language": str | None, "transport": str | None,
      "outcome": {str: str},           # end status / disposition, when mapped
      "turns": [{"role": "agent" | "caller", "text": str, "trace": dict | None}],
      "fields": [{"key": str, "value": str, "status": str | None, "attempts": int | None}],
    }

Caller identity (phone number, user record) is deliberately NOT part of it: only mapped
facts are read, and never from inside a caller/user/customer block.
"""
import json
import re

from app.core.call_sources import json_api
from app.core.call_sources.base import CallSourceError

# agents.kind for an agent added only to analyse its recorded calls ("Analyze real calls"
# -> new agent). It has no endpoint and no customer link, so it never appears where
# crash tests are launched — only its calls are ever analysed.
CALL_LOG_KIND = "call_log"

# Call ids are put into a URL path, so only plain id characters are accepted.
CALL_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{3,128}$")


def valid_call_id(call_id: str) -> bool:
    return bool(CALL_ID_RE.fullmatch(call_id or "")) and ".." not in call_id


def source_from_row(row: dict) -> dict:
    """A call_sources row as the reader needs it (mapping and headers parsed)."""
    r = dict(row)
    try:
        r["mapping"] = json.loads(r.get("mapping_json") or "null")
    except (TypeError, ValueError):
        r["mapping"] = None
    try:
        headers = json.loads(r.get("headers_json") or "{}")
    except (TypeError, ValueError):
        headers = {}
    r["headers"] = headers if isinstance(headers, dict) else {}
    return r


# --- extra request headers ---------------------------------------------------------------
MAX_HEADERS = 10
HEADER_VALUE_MAX_CHARS = 4000
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,63}$")
# Set by AgentShield itself (the token goes in Authorization) or by the HTTP client.
_RESERVED_HEADERS = {"authorization", "host", "content-length", "connection",
                     "transfer-encoding", "content-type"}
# Header values that are credentials: stored like the token, never shown back.
_SECRET_HEADER_RE = re.compile(r"key|token|secret|auth|password|passwd|cookie|signature|session|credential", re.I)


def is_secret_header(name: str) -> bool:
    return bool(_SECRET_HEADER_RE.search(name or ""))


def clean_headers(headers: dict | None, saved: dict | None = None) -> dict[str, str]:
    """Validated extra headers. An empty value keeps the saved value for that header (so a
    secret header never has to be re-typed); a header left out is removed."""
    saved = {k.lower(): (k, v) for k, v in (saved or {}).items()}
    out: dict[str, str] = {}
    for name, value in (headers or {}).items():
        name = str(name).strip()
        if not name:
            continue
        if not _HEADER_NAME_RE.fullmatch(name):
            raise CallSourceError(f"'{name[:40]}' isn't a valid header name", 400)
        if name.lower() in _RESERVED_HEADERS:
            raise CallSourceError(
                f"the {name} header is set by AgentShield — use the API token field for the token", 400
            )
        value = "" if value is None else str(value).strip()
        if not value and name.lower() in saved:
            value = saved[name.lower()][1]
        if not value:
            raise CallSourceError(f"give the {name} header a value", 400)
        if len(value) > HEADER_VALUE_MAX_CHARS or any(c in value for c in "\r\n"):
            raise CallSourceError(f"the {name} header value isn't valid", 400)
        out[name] = value
    if len(out) > MAX_HEADERS:
        raise CallSourceError(f"at most {MAX_HEADERS} extra headers", 400)
    return out


def public_headers(headers: dict | None) -> list[dict]:
    """Headers as the UI may see them: secret values masked (last 4 characters only)."""
    out = []
    for name, value in (headers or {}).items():
        secret = is_secret_header(name)
        out.append({
            "name": name,
            "value": None if secret else value,
            "secret": secret,
            "hint": (value[-4:] if secret and len(value) >= 12 else ""),
        })
    return out


__all__ = [
    "CALL_LOG_KIND", "CallSourceError", "clean_headers", "is_secret_header", "json_api",
    "public_headers", "source_from_row", "valid_call_id",
]
