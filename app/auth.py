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
"""
import hashlib
import hmac
import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from app.config import API_TOKEN_HASHES, API_TOKENS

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


def require_token(request: Request) -> str:
    """FastAPI dependency: the caller's token name, or 401. Allows everything when auth
    is off."""
    if not auth_enabled():
        return "anonymous"
    if request.method == "OPTIONS":  # CORS preflight never carries the header
        return "preflight"
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    name = token_name(token.strip()) if scheme.lower() == "bearer" and token.strip() else None
    if name is None:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return name


router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me")
def me(name: str = Depends(require_token)) -> dict:
    """Used by the sign-in page to check a token. 200 with the token's name, or 401."""
    return {"name": name, "auth_enabled": auth_enabled()}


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
