from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sub_pool_client.errors import (
    PoolAcquireTimeoutError,
    PoolAuthError,
    PoolConnectionError,
    PoolError,
    PoolLeaseEndedError,
    PoolProtocolError,
    PoolUpstreamError,
)
from sub_pool_client._client_id import client_version as _client_version

if TYPE_CHECKING:
    from sub_pool_client.client import PooledClient
    from sub_pool_client.codex import PooledCodexClient
    from sub_pool_client.egress_sidecar import LocalEgressProxy

__version__ = _client_version()
__all__ = [
    "LocalEgressProxy",
    "PooledClient",
    "PooledCodexClient",
    "PoolError",
    "PoolConnectionError",
    "PoolAuthError",
    "PoolAcquireTimeoutError",
    "PoolLeaseEndedError",
    "PoolUpstreamError",
    "PoolProtocolError",
]


def __getattr__(name: str) -> Any:
    if name == "PooledClient":
        from sub_pool_client.client import PooledClient
        return PooledClient
    if name == "PooledCodexClient":
        from sub_pool_client.codex import PooledCodexClient
        return PooledCodexClient
    if name == "LocalEgressProxy":
        from sub_pool_client.egress_sidecar import LocalEgressProxy
        return LocalEgressProxy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
