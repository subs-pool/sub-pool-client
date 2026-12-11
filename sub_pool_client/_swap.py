"""Mid-session account swap.

When the health watcher reports the current lease's account has cooled,
this module rotates the on-disk credential to a different account:

  1. POST /credentials/lease (pool strategy picks an AVAILABLE account,
     not the one we're trying to swap away from — because the strategy
     already skips COOLING accounts).
  2. Atomically update the caller's `current` container AND
     .credentials.json (sync block, no await between).
  3. Best-effort DELETE the old lease.

The order in step 2 is load-bearing — see the race-safety contract in
`swap_credentials` below.

The `claude` CLI re-reads .credentials.json across requests (empirically
verified: a /login in one window flips the running `claude` in another
window to the newly-written identity, observable via `/cost`), so the
swap is transparent to the user — next prompt round-trips on the new
account.

If every account in the pool is currently cooling, the strategy returns
503. We raise `NoSwapAvailable`; the watcher swallows it and retries on
the next tick.
"""
from __future__ import annotations

from contextlib import suppress
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Callable

import httpx

if TYPE_CHECKING:
    from sub_pool_client._cli_core import PoolHTTP
    from sub_pool_client._cli_provider import CliProvider

log = logging.getLogger(__name__)


class NoSwapAvailable(Exception):
    """Pool has no other healthy account to switch to right now."""


async def swap_credentials(
    pool: "PoolHTTP", current: dict, session_dir: Path,
    provider: "CliProvider",
    *, account: str | None = None, required_model: str | None = None,
    on_before_write: Callable[[dict], None] | None = None,
) -> dict:
    """Replace the lease backing `session_dir` with a fresh one.

    `current` is the same mutable container the refresh / health tasks
    read out of (`{"lease": <lease dict>}`); we mutate it in place so
    those tasks pick up the new lease_id without any restart plumbing.

    Race-safety contract — this is why `current` is a parameter rather
    than something the caller assigns after we return:

      The token-refresh task captures `current["lease"]["lease_id"]`
      pre-call, awaits `pool.refresh_token`, then re-checks the lease_id
      to detect a concurrent swap (`_refresh_once`). For that guard to
      catch us, `current["lease"]` must be advanced to the new lease
      BEFORE any further `await` in this function — otherwise refresh
      can wake up while we're suspended on `pool.release`, still see the
      old lease_id, and clobber `.credentials.json` with a stale token.

      So: update `current` + disk inside a sync block, THEN await release.

    Returns the new lease dict (also stored at `current["lease"]`).
    """
    old_lease_id = current["lease"]["lease_id"]
    try:
        # Carry the session's model into the replacement lease too — swapping
        # onto an account whose sub-cap for that model is spent would just
        # trade one 429 for the next.
        new_lease = await pool.lease(
            provider, account=account, required_model=required_model,
        )
    except httpx.HTTPStatusError as e:
        # 503 = strategy says no candidate (all cooling / invalid).
        # Anything else: surface as no-swap-available so the watcher
        # backs off; we don't want to nuke the existing lease over a
        # transient pool blip.
        raise NoSwapAvailable(
            f"pool returned {e.response.status_code}: "
            f"{e.response.text[:120]}"
        ) from e
    except httpx.HTTPError as e:
        raise NoSwapAvailable(f"pool unreachable: {e}") from e

    return await apply_swap_lease(
        pool, current, new_lease, session_dir, provider,
        on_before_write=on_before_write,
    )


async def apply_swap_lease(
    pool: "PoolHTTP",
    current: dict,
    new_lease: dict,
    session_dir: Path,
    provider: "CliProvider",
    *,
    on_before_write: Callable[[dict], None] | None = None,
) -> dict:
    """Apply an already-acquired replacement lease to `session_dir` and `current`.

    Enforces the same race-safety and cleanup guarantees as `swap_credentials`:
    rejects a no-op same `lease_id`, uses `write_new_account` only when the
    account identity changed, releases `new_lease` if writing to disk fails,
    mutates `current["lease"]` before awaiting release of the old lease.
    """
    old_lease_id = current["lease"]["lease_id"]
    if new_lease.get("lease_id") == old_lease_id:
        # Strategy handed back the same lease — happens if the CLI passes
        # `account=` and that account is still the only candidate. Not a
        # real swap; treat as nothing-to-do so we don't churn.
        raise NoSwapAvailable("strategy returned the same lease_id")

    # === Sync block — no await between egress cutover, disk write, and current update.
    # Run `on_before_write` (e.g. severing Account A's keep-alive egress tunnels
    # and switching the local sidecar to Account B's token) BEFORE writing Account
    # B's credentials to disk and BEFORE awaiting `pool.release`, so the running
    # CLI can never transmit Account B's token down Account A's proxy tunnel.
    cutover_applied = False
    try:
        old = current["lease"]
        identity_key = ("pool_account_id" if old.get("pool_account_id") is not None
                        and new_lease.get("pool_account_id") is not None else "account")
        writer = provider.write_credentials
        if provider.write_new_account and old.get(identity_key) != new_lease.get(identity_key):
            writer = provider.write_new_account
        if on_before_write is not None:
            on_before_write(new_lease)
            cutover_applied = True
        writer(session_dir / provider.cred_filename, new_lease)
    except BaseException:
        # Roll back egress cutover if credential write failed so disk & proxy stay aligned.
        if cutover_applied and on_before_write is not None:
            with suppress(Exception):
                on_before_write(current["lease"])
        # Release the unused replacement lease so a disk failure doesn't leak it.
        with suppress(Exception):
            await pool.release(new_lease["lease_id"])
        raise
    swapped_at = time.time()
    new_id = new_lease["lease_id"]
    current["lease"] = new_lease
    current["lease_swapped_at"] = swapped_at
    current["lease_swapped_lease_id"] = new_id
    current["token_rotated_at"] = swapped_at
    current["token_rotated_lease_id"] = new_id
    # === End sync block.

    # Best-effort cleanup of the now-cooled lease. Even if release fails
    # the swap has already taken effect.
    await pool.release(old_lease_id)
    log.info("swapped lease %s → %s (account %s)",
             old_lease_id, new_lease["lease_id"], new_lease.get("account"))
    return new_lease
