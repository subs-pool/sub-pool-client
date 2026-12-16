"""Background health watcher for an active lease.

Polls `/credentials/lease/{id}/health` on a slow cadence and invokes
`on_unhealthy` when the lease's underlying account stops being healthy
(typically: usage_refresh_loop just marked it COOLING because the plan
window hit ≥95%). The handler is expected to perform an account swap
(see `_swap.swap_credentials`).

Transient failures (network blips, 5xx) are swallowed and retried on the
next tick — the watcher's job is to be quietly reliable, not noisy. Two
answers end it instead: 401/403 (the API key is rejected; the owner's
HTTP layer stops the rest of lease maintenance), and a lease that stays
gone after `MAX_REACQUIRE_ATTEMPTS` re-leases.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

import httpx

from sub_pool_client._shared import jittered

log = logging.getLogger(__name__)


# Sentinel returned by `on_unhealthy` to stop watching immediately (e.g.
# fixed-account / --no-swap mode on 410, or cold-swap restarting the child).
STOP_WATCHING = object()


class HealthWatcher:
    # Consecutive re-lease attempts for a gone lease before giving up; the
    # tick interval doubles after each one that didn't bring the lease back.
    MAX_REACQUIRE_ATTEMPTS = 5
    STOP = STOP_WATCHING

    def __init__(
        self,
        *,
        fetch: Callable[[], Awaitable[dict[str, Any]]],
        on_unhealthy: Callable[[dict[str, Any]], Awaitable[None]],
        on_healthy: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        interval_s: float = 30.0,
        stop_event: asyncio.Event | None = None,
    ):
        # `fetch` is a no-argument coroutine that returns the health dict
        # — passed as a closure so it captures the *current* lease id
        # even after a swap rotates it (the CLI updates the captured lease
        # in place via a small mutable container).
        self._fetch = fetch
        self._on_unhealthy = on_unhealthy
        # Sees every healthy answer, for fields beyond the verdict (the CLI
        # uses `token_expires_at` to catch a token rotated out from under it).
        self._on_healthy = on_healthy
        self._interval_s = interval_s
        self._stop_event = stop_event

    async def _sleep_or_stop(self, delay_s: float) -> bool:
        """Sleep `delay_s` seconds; return True if `stop_event` fired."""
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is None:
            await asyncio.sleep(delay_s)
            return False
        if stop_event.is_set():
            return True
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=delay_s)
            return True
        except asyncio.TimeoutError:
            return stop_event.is_set()

    async def run(self) -> None:
        # Re-leases attempted since the lease was last seen alive. A tick that
        # still finds it gone means the previous attempt failed.
        stop_event = getattr(self, "_stop_event", None)
        reacquires = 0
        while True:
            try:
                if await self._sleep_or_stop(jittered(self._interval_s * 2 ** reacquires)):
                    return
            except asyncio.CancelledError:
                return
            if stop_event is not None and stop_event.is_set():
                return
            try:
                data = await self._fetch()
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (401, 403):
                    return
                if e.response.status_code in (404, 410):
                    # Our CURRENT lease died server-side while the session is
                    # still live: reaped after a health-poll gap (e.g. the host
                    # slept past LEASE_TTL_S), externally released, or the
                    # account deleted. Giving up here is what left a long
                    # session 401ing forever with no recovery. Instead recover
                    # through the same swap handler — it re-leases a fresh
                    # account (releasing the dead one is best-effort) — then
                    # keep watching the new lease. `lease_gone` tells the
                    # handler this is a re-lease, so a same-account replacement
                    # (new lease_id) is still adopted rather than discarded as
                    # "nothing to swap to".
                    #
                    # Operator note: because of this, a bare DELETE of the lease
                    # no longer evicts a live client — it re-leases within one
                    # tick (possibly onto the same account). To take an account
                    # out from under a running session, DISABLE the account
                    # (re-lease then 503s and the client quietly waits it out) or
                    # revoke its api-key.
                    #
                    # Bounded: each failed attempt doubles the wait, and after
                    # MAX_REACQUIRE_ATTEMPTS we stop rather than keep leasing.
                    if reacquires >= self.MAX_REACQUIRE_ATTEMPTS:
                        log.error("lease still gone after %d re-lease attempts; "
                                  "giving up on it", reacquires)
                        return
                    reacquires += 1
                    try:
                        res = await self._on_unhealthy({
                            "healthy": False,
                            "state": "gone",
                            "lease_gone": True,
                            "status_code": e.response.status_code,
                            "reason": f"lease gone ({e.response.status_code}); "
                                      f"re-leasing",
                        })
                    except asyncio.CancelledError:
                        return
                    except Exception as ex:  # noqa: BLE001
                        log.warning("re-lease after %s raised: %s",
                                    e.response.status_code, ex)
                    else:
                        if res is self.STOP:
                            return
                    continue
                # Other 4xx/5xx — log and keep going.
                log.debug("health probe http error: %s", e)
                continue
            except (httpx.HTTPError, asyncio.TimeoutError) as e:
                log.debug("health probe network error: %s", e)
                continue
            except Exception as e:  # noqa: BLE001
                log.debug("health probe unexpected: %s", e)
                continue

            if stop_event is not None and stop_event.is_set():
                return
            reacquires = 0
            if data.get("healthy"):
                if self._on_healthy is not None:
                    try:
                        await self._on_healthy(data)
                    except asyncio.CancelledError:
                        return
                    except Exception as e:  # noqa: BLE001
                        log.warning("on_healthy handler raised: %s", e)
                continue

            try:
                res = await self._on_unhealthy(data)
            except asyncio.CancelledError:
                return
            except Exception as e:  # noqa: BLE001
                log.warning("on_unhealthy handler raised: %s", e)
            else:
                if res is self.STOP:
                    return
