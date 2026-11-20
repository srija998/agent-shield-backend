"""Shared HTTP plumbing for call-source readers: one authenticated GET, clear errors."""
import logging

import httpx

from app.config import CALL_SOURCE_TIMEOUT_S

log = logging.getLogger(__name__)


ERROR_REASON_MAX_CHARS = 200


def _error_reason(resp: httpx.Response) -> str:
    """The platform's own short error message (its `detail` / `message` / `error` field),
    so the tester sees WHY a request was rejected. Only that one message is passed on —
    never the rest of the response body."""
    try:
        body = resp.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    for key in ("detail", "message", "error", "error_description", "title"):
        value = body.get(key)
        if isinstance(value, dict):
            value = value.get("message") or value.get("detail")
        if isinstance(value, list) and value and isinstance(value[0], dict):
            # e.g. FastAPI validation errors: [{"loc": [...], "msg": "..."}]
            first = value[0]
            loc = ".".join(str(x) for x in first.get("loc", []) if x != "query")
            value = f"{loc}: {first.get('msg')}" if loc else first.get("msg")
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())[:ERROR_REASON_MAX_CHARS]
    return ""


class CallSourceError(Exception):
    """A call source could not be read. `status` is the HTTP status our API returns."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.message = message
        self.status = status


async def get_json(source: dict, path: str, params: dict | None = None) -> object:
    """GET {base_url}{path} with the source's Bearer token; parsed JSON back.

    Every failure becomes a CallSourceError whose message tells the user what to do. The
    token never appears in a message or a log line.
    """
    token = (source.get("token") or "").strip()
    if not token:
        raise CallSourceError("this call source has no token — add one and try again", 400)
    url = str(source.get("base_url") or "").rstrip("/") + path
    try:
        async with httpx.AsyncClient(timeout=CALL_SOURCE_TIMEOUT_S) as client:
            resp = await client.get(
                url, params=params,
                headers={**(source.get("headers") or {}), "Authorization": f"Bearer {token}"},
            )
    except httpx.TimeoutException as e:
        raise CallSourceError(
            f"the call source did not answer within {CALL_SOURCE_TIMEOUT_S:g}s", 504
        ) from e
    except httpx.HTTPError as e:
        raise CallSourceError(
            f"could not reach the call source ({type(e).__name__}) — check the base URL", 502
        ) from e

    if resp.status_code in (401, 403):
        raise CallSourceError(
            "the call source refused the token (expired or no access) — update the token", 400
        )
    if resp.status_code == 404:
        raise CallSourceError("not found on the call source (check the base URL or call id)", 404)
    if resp.status_code >= 400:
        reason = _error_reason(resp)
        log.warning("call source %s answered HTTP %s: %s", path, resp.status_code, reason or "-")
        raise CallSourceError(
            f"the call source answered HTTP {resp.status_code} for {path}"
            + (f": {reason}" if reason else "")
            + (" — check the path, its query parameters and any extra headers the platform needs"
               if resp.status_code in (400, 405, 422) else ""),
            502,
        )
    try:
        return resp.json()
    except ValueError as e:
        raise CallSourceError(
            "the call source did not return JSON — check the base URL", 502
        ) from e
