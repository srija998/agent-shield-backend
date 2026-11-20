"""API-token authentication.

DevOps creates a token with `python scripts/create_api_token.py <name>`, hands the token to
the person, and puts only its SHA-256 hash in the API_TOKEN_HASHES env var (a Kubernetes
Secret in production). The API never stores or logs a raw token.

Every request (except /health, /ready, /twilio/* and CORS preflights) must send
`Authorization: Bearer <token>`. When API_TOKEN_HASHES is empty, auth is OFF — handy for
local dev — and a warning is logged at startup.
"""
import hashlib
import hmac
import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from app.config import API_TOKEN_HASHES

log = logging.getLogger(__name__)

# Token hashes are 64 lowercase hex characters (SHA-256).
_HEX64 = set("0123456789abcdef")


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


_TOKENS: dict[str, str] = parse_token_hashes(API_TOKEN_HASHES)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def auth_enabled() -> bool:
    return bool(_TOKENS)


def token_name(token: str) -> str | None:
    """The token's name if it is valid, else None. Compared in constant time."""
    digest = hash_token(token)
    found = None
    for known, name in _TOKENS.items():
        if hmac.compare_digest(digest, known):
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
    if auth_enabled():
        log.info("API token auth is ON (%d token(s) configured)", len(_TOKENS))
    else:
        log.warning("API_TOKEN_HASHES is empty: API token auth is OFF — anyone can call the API")
