"""Temporal client — the one place that knows how to reach the server.

Kept separate from the worker so FastAPI can start workflows without importing any worker
code, and so the address/namespace live in exactly one place.

The connection is made lazily and then cached. Two deliberate consequences:

* FastAPI still boots with no Temporal server running. Connecting at startup would make
  the API refuse to start whenever the workflow engine is down, which is a worse failure
  than a single endpoint returning 503.
* Only the first request that needs Temporal pays the gRPC handshake. The client is
  safe to share and reconnects internally, so there is nothing to pool or recycle.
"""
import asyncio

from temporalio.client import Client
from temporalio.service import TLSConfig

from app.temporal.auth import AgentShieldAuthInterceptor
from app.config import (
    TEMPORAL_ADDRESS,
    TEMPORAL_API_KEY,
    TEMPORAL_NAMESPACE,
    TEMPORAL_TLS,
    TEMPORAL_TLS_CA_PATH,
    TEMPORAL_TLS_CERT_PATH,
    TEMPORAL_TLS_KEY_PATH,
    TEMPORAL_TLS_SERVER_NAME,
)

_client: Client | None = None
_lock = asyncio.Lock()


def _read(path: str) -> bytes | None:
    if not path:
        return None
    with open(path, "rb") as f:
        return f.read()


def tls_config() -> TLSConfig | bool:
    """TLS settings from the TEMPORAL_* env vars (see app.config).

    False (plain connection, e.g. a local dev server) unless TLS is asked for explicitly or
    implied by an API key or a client certificate.
    """
    cert, key = _read(TEMPORAL_TLS_CERT_PATH), _read(TEMPORAL_TLS_KEY_PATH)
    ca = _read(TEMPORAL_TLS_CA_PATH)
    if not (TEMPORAL_TLS or TEMPORAL_API_KEY or cert or ca):
        return False
    if not (cert or ca or TEMPORAL_TLS_SERVER_NAME):
        return True  # system CA bundle, default server name
    return TLSConfig(
        server_root_ca_cert=ca,
        client_cert=cert,
        client_private_key=key,
        domain=TEMPORAL_TLS_SERVER_NAME or None,
    )


async def get_client() -> Client:
    """Connect to the Temporal server, reusing the connection after the first call.

    Raises if the server is unreachable — callers decide what that means for them. A
    failed connection is not cached, so the next call retries rather than being stuck.
    """
    global _client
    if _client is not None:
        return _client
    async with _lock:
        # Re-check: another request may have connected while this one waited.
        if _client is None:
            _client = await Client.connect(
                TEMPORAL_ADDRESS,
                namespace=TEMPORAL_NAMESPACE,
                tls=tls_config(),
                api_key=TEMPORAL_API_KEY or None,
                # Signs every workflow start with the current request's API token, so
                # the worker can check it (app.temporal.auth).
                interceptors=[AgentShieldAuthInterceptor()],
            )
    return _client


async def reset_client() -> None:
    """Drop the cached connection. For tests, and for reconnecting after a config change."""
    global _client
    async with _lock:
        _client = None
