"""API-token authentication.

DevOps creates tokens and gives one to each person. The backend learns about them from
either (or both) of two env vars, normally set from a Kubernetes Secret:

  API_TOKENS        — the tokens themselves, comma-separated. Simplest: e.g. paste the
                      output of `openssl rand -base64 32`.
  API_TOKEN_HASHES  — "name:sha256hex" entries, from `python scripts/create_api_token.py
                      <name>`. Safer if the config leaks: only fingerprints are stored.

Every request (except /health, /ready, /twilio/* and CORS preflights) must send
`Authorization: Bearer <token>`. Tokens are compared by SHA-256 hash in constant time, and
the API never logs a token.

Neither var set → auth is OFF (local dev) and a warning is logged at startup. Set but
with no usable entry → auth stays ON and every request is refused (fail closed), so a
config mistake never opens the API to everyone.

Tenant access (migration 0008): the tokens above are ADMINS (every tenant, every
environment, can manage tokens). Admins create the other tokens in the app; those live in
the api_tokens table (fingerprint only), each tied to one tenant and the environments it
may test in, with an optional expiry, and can be revoked. Auth is ON whenever API_TOKENS /
API_TOKEN_HASHES are set; with auth OFF every caller is treated as an admin.
"""
import hashlib
import hmac
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request

from app.config import API_TOKEN_HASHES, API_TOKENS, ENVIRONMENTS

log = logging.getLogger(__name__)

# Token hashes are 64 lowercase hex characters (SHA-256).
_HEX64 = set("0123456789abcdef")
# Shorter plain tokens are refused: easy to guess. `openssl rand -base64 32` gives 44.
MIN_TOKEN_LENGTH = 16


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def parse_token_hashes(entries: list[str]) -> dict[str, str]:
    """`["name:hash", "hash", ...]` -> {hash: name}. Bad entries are skipped with an error
    log, so one typo doesn't lock everyone out."""
    out: dict[str, str] = {}
    for i, entry in enumerate(entries):
        name, sep, digest = entry.rpartition(":")
        if not sep:
            name = f"token-{i + 1}"
        digest = digest.strip().lower()
        if len(digest) != 64 or not set(digest) <= _HEX64:
            log.error("API_TOKEN_HASHES entry #%d is not a SHA-256 hex hash; ignored", i + 1)
            continue
        out[digest] = name.strip() or f"token-{i + 1}"
    return out


def parse_plain_tokens(tokens: list[str]) -> dict[str, str]:
    """`["tok1", "tok2"]` -> {hash: "api-token-N"}. Too-short tokens are skipped."""
    out: dict[str, str] = {}
    for i, token in enumerate(tokens):
        if len(token) < MIN_TOKEN_LENGTH:
            log.error(
                "API_TOKENS entry #%d is shorter than %d characters; ignored",
                i + 1, MIN_TOKEN_LENGTH,
            )
            continue
        out[hash_token(token)] = f"api-token-{i + 1}"
    return out


# Whether any token config was given at all — decides auth ON/OFF, even if every entry
# turned out to be unusable.
_CONFIGURED: bool = bool(API_TOKEN_HASHES or API_TOKENS)
_TOKENS: dict[str, str] = {**parse_plain_tokens(API_TOKENS), **parse_token_hashes(API_TOKEN_HASHES)}


def auth_enabled() -> bool:
    return _CONFIGURED or bool(_TOKENS)


@dataclass(frozen=True)
class Caller:
    """Who is calling: an admin (every tenant, every environment), or a tenant's token
    limited to its `environments`."""
    name: str
    is_admin: bool = True
    tenant_id: int | None = None
    tenant_name: str | None = None
    environments: tuple[str, ...] = field(default_factory=tuple)
    token_id: int | None = None

    def allows(self, environment: str) -> bool:
        return self.is_admin or environment in self.environments

    def allowed_environments(self) -> list[str]:
        return list(ENVIRONMENTS) if self.is_admin else [e for e in ENVIRONMENTS if e in self.environments]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Caller | None":
        if not isinstance(d, dict) or not d:  # workflows from before tenants recorded a name
            return None
        return cls(**{**d, "environments": tuple(d.get("environments") or ())})


ANONYMOUS = Caller("anonymous")
# A token's last_used_at is refreshed at most this often, not on every request.
_TOUCH_EVERY = timedelta(minutes=5)


def _expired(expires_at: str | None, now: datetime) -> bool:
    return bool(expires_at) and datetime.fromisoformat(expires_at) <= now


def _db_caller(row: dict | None) -> Caller | None:
    """The Caller for an api_tokens row, or None if it is revoked or expired."""
    now = datetime.now(timezone.utc)
    if row is None or row["revoked_at"] or _expired(row["expires_at"], now):
        return None
    last = row["last_used_at"]
    if not last or now - datetime.fromisoformat(last) > _TOUCH_EVERY:
        from app.db import touch_api_token

        try:
            touch_api_token(row["id"])
        except Exception:
            # Logs the api_tokens row id only — never the token or its fingerprint.
            log.warning("could not record last use (api_tokens row id %s)", row["id"], exc_info=True)
    return Caller(
        name=row["name"], is_admin=row["is_admin"], tenant_id=row["tenant_id"],
        tenant_name=row.get("tenant_name"), environments=tuple(row["environments"] or ()),
        token_id=row["id"],
    )


def _db_token(digest: str) -> dict | None:
    """The api_tokens row with this fingerprint. A database error refuses the token (fail
    closed) instead of failing the request."""
    from app.db import get_api_token_by_hash

    try:
        return get_api_token_by_hash(digest)
    except Exception:
        log.error("could not look up an API token in the database", exc_info=True)
        return None


def caller_from_token(token: str) -> Caller | None:
    """Who this token is: a configured (admin) token, or a valid one from api_tokens."""
    name = token_name(token)
    if name is not None:
        return Caller(name)
    return _db_caller(_db_token(hash_token(token)))


def token_name(token: str) -> str | None:
    """The token's name if it is valid, else None. Compared in constant time."""
    digest = hash_token(token)
    found = None
    for known, name in _TOKENS.items():
        if hmac.compare_digest(digest, known):
            found = name
    return found


def sign_with_token(token: str, message: str) -> str:
    """HMAC-SHA256 of `message`, keyed by the token's SHA-256 fingerprint.

    Lets a caller prove it holds a token without sending the token itself: used for
    Temporal (app.temporal.auth), where everything sent is stored in workflow history.
    Keyed by the fingerprint, not the raw token, so the server can check it with only
    API_TOKEN_HASHES configured.
    """
    return hmac.new(
        hash_token(token).encode("ascii"), message.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def caller_from_signature(message: str, signature: str) -> Caller | None:
    """The Caller whose token produced `signature` for `message` (see sign_with_token):
    a configured admin token, or a valid token from api_tokens. None otherwise."""
    name = token_name_from_signature(message, signature)
    if name is not None:
        return Caller(name)
    from app.db import list_api_token_hashes

    try:
        hashes = list_api_token_hashes()
    except Exception:
        log.error("could not read API tokens from the database", exc_info=True)
        return None
    for digest in hashes:
        expected = hmac.new(digest.encode("ascii"), message.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(expected, signature):
            return _db_caller(_db_token(digest))
    return None


def token_name_from_signature(message: str, signature: str) -> str | None:
    """The name of the configured token that produced `signature` for `message`, else None.

    The counterpart of sign_with_token. Every configured token is tried, in constant time
    per comparison. Note: this makes a token's fingerprint enough to sign with, so treat
    API_TOKEN_HASHES as a secret (it already lives in .env / a Kubernetes Secret).
    """
    found = None
    for known, name in _TOKENS.items():
        expected = hmac.new(known.encode("ascii"), message.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(expected, signature):
            found = name
    return found


def require_token(request: Request) -> Caller:
    """FastAPI dependency: who is calling, or 401 (unknown, revoked or expired token).
    With auth off everyone is an admin."""
    if not auth_enabled() or request.method == "OPTIONS":  # preflight carries no header
        return ANONYMOUS
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    caller = caller_from_token(token.strip()) if scheme.lower() == "bearer" and token.strip() else None
    if caller is None:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.caller = caller
    return caller


def request_caller(request: Request) -> Caller:
    """FastAPI dependency: the caller require_token found for this request. Every protected
    router runs require_token first (app.main), so this never checks the token again. A
    router mounted without it has no caller: no restriction, as before tenants."""
    return getattr(request.state, "caller", ANONYMOUS)


router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me")
def me(caller: Caller = Depends(require_token)) -> dict:
    """Used by the sign-in page to check a token. 200 with who the token is — its name,
    whether it is an admin, its tenant and the environments it may use — or 401."""
    return {
        "name": caller.name,
        "auth_enabled": auth_enabled(),
        "is_admin": caller.is_admin,
        "tenant_id": caller.tenant_id,
        "tenant_name": caller.tenant_name,
        "environments": caller.allowed_environments(),
    }


def log_auth_mode() -> None:
    if not auth_enabled():
        log.warning(
            "API_TOKENS and API_TOKEN_HASHES are empty: API token auth is OFF — "
            "anyone can call the API"
        )
    elif not _TOKENS:
        log.error(
            "API token auth is ON but no configured token is usable — every request will "
            "be refused. Check API_TOKENS / API_TOKEN_HASHES."
        )
    else:
        log.info("API token auth is ON (%d token(s) configured)", len(_TOKENS))
