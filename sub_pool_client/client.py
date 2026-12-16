"""PooledClient — credential-broker mode with cross-process shared dir.

The pool is a credential broker, not a request proxy. This client:

  1. `__aenter__`:
       - flocks a shared dir keyed by (pool_url, api_key, user_id, model)
       - if nobody else holds a lease here: POST /credentials/lease,
         write the full OAuth bundle to $SHARED/.credentials.json
       - otherwise: just add our pid to the holders list and reuse the
         already-present .credentials.json
       - unlock
       - spawn `ClaudeSDKClient` locally with env[CLAUDE_CONFIG_DIR]=$SHARED

  2. CLI runs: multiple concurrent CLI subprocesses (from parallel
     PooledClient instances) share one .credentials.json. When the
     access_token nears expiry, whichever CLI trips first refreshes via
     Anthropic directly and writes back atomically; siblings pick up the
     new bundle on their next 401 → reread → retry cycle. Same pattern
     native CC uses for its own multi-process coordination.

  3. `__aexit__`:
       - flocks + removes our pid from holders, adding this holder's token
         usage (from the ResultMessages it received) to the shared tally
       - if holders now empty: DELETE the lease to the pool carrying that
         tally as `usage` — one report for the whole shared session — then
         rmtree the shared dir.

The `CLAUDE_CODE_OAUTH_TOKEN` env-var approach is gone. `CLAUDE_CONFIG_DIR`
is what the CLI writes/reads, and that's what we share.

## Cross-machine note

If two consumers on DIFFERENT machines try to hold leases for the same
account, the shared-dir mechanism can't coordinate — each host has its
own filesystem. Expect `invalid_grant` the moment one side refreshes.
Scale by adding accounts, not by cross-host sharing.
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, AsyncIterator

import claude_agent_sdk
import httpx
from claude_agent_sdk import (  # type: ignore
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ClaudeSDKError,
    ResultMessage,
)

from sub_pool_client._client_id import client_headers
from sub_pool_client import _egress_proxy, _usage
from sub_pool_client._health_watcher import HealthWatcher, STOP_WATCHING
from sub_pool_client._shared import (
    DEFAULT_COLD_CONTINUE_PROMPT,
    shielded_cleanup,
    error_fields,
    NO_SWAP_ENV_VAR,
    POOL_ENV_VARS,
    env_flag,
    CLAUDE_BYPASS_ENV_VARS,
    check_claude_settings_conflicts,
    clone_claude_session_with_new_id,
    find_latest_claude_session_id,
    looks_like_rate_limit_or_auth_error,
    resolve_swap_mode,
    LeaseRequestId,
    check_pool_url,
    cleanup_dir,
    cleanup_dir_if_released,
    dir_key,
    fixed_request_key,
    jittered,
    locked_meta,
    next_refresh_sleep,
    release_lease,
    restore_claude_config,
    shared_dir,
    snapshot_claude_config,
    sweep_stale_dirs_once,
    sync_claude_config,
    token_is_stale,
    write_credentials,
)
from sub_pool_client.errors import (
    PoolAuthError,
    PoolConnectionError,
    PoolError,
    PoolLeaseEndedError,
    PoolUpstreamError,
)

log = logging.getLogger(__name__)

# Announces a mid-session `/clear`. Absent from older SDKs; the zeroed totals
# are then still caught as a counter going backwards (see _usage.ClaudeResults).
_ConversationReset = getattr(claude_agent_sdk, "ConversationResetMessage", None)


class PooledClient(ClaudeSDKClient):
    """Drop-in replacement for `ClaudeSDKClient` that leases credentials
    from a sub-pool instance before spawning the SDK subprocess."""

    def __init__(
        self,
        options: ClaudeAgentOptions | None = None,
        *,
        pool_url: str | None = None,
        api_key: str | None = None,
        user_id: str | None = None,
        request_id: str | None = None,
        required_model: str | None = None,
        required_features: list[str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        health_interval_s: float = 30.0,
        allow_account_swap: bool | None = None,
        swap_mode: str | None = None,
        max_cold_swaps: int = 5,
        cold_swap_continue_prompt: str = DEFAULT_COLD_CONTINUE_PROMPT,
    ):
        self._pool_url = (pool_url or os.environ.get("SUB_POOL_URL", "")).rstrip("/")
        self._api_key = api_key or os.environ.get("SUB_POOL_KEY", "")
        if not self._pool_url:
            raise ValueError("pool_url required (set SUB_POOL_URL)")
        if not self._api_key:
            raise ValueError("api_key required (set SUB_POOL_KEY)")
        check_pool_url(self._pool_url)

        self._user_id = user_id
        self._request_id_req = request_id
        # request_id for our own lease POSTs (see LeaseRequestId); never the
        # caller's, so a swap can't be deduped back onto the current lease.
        self._lease_rid = LeaseRequestId()
        self._required_model = required_model
        self._required_features = list(required_features or [])
        self._health_interval_s = health_interval_s
        # Account swap policy:
        #   - "cold" (default): cleanly restart the Claude subprocess on a
        #     replacement account, cloning the transcript under a fresh UUID
        #     sessionId and resuming via `resume=<new_uuid>` (no --fork-session).
        #   - "hot": legacy in-process .credentials.json overwrite.
        #   - "off" (allow_account_swap=False / SUB_POOL_NO_SWAP=1): never swap.
        self._swap_mode = resolve_swap_mode(
            swap_mode=swap_mode,
            allow_swap=allow_account_swap,
            default_mode="cold",
        )
        self._allow_account_swap = self._swap_mode != "off"
        self._max_cold_swaps = max(0, int(max_cold_swaps))
        self._cold_swap_continue_prompt = cold_swap_continue_prompt or DEFAULT_COLD_CONTINUE_PROMPT
        self._swap_disabled_logged_lease: str | None = None

        # Caller-supplied options are never mutated; we copy to attach env.
        self._base_options = copy.copy(options) if options else ClaudeAgentOptions()
        self._base_options.env = dict(self._base_options.env or {})

        # Token usage of this holder's SDK session, read off the ResultMessages
        # it receives (see receive_messages). A resumed / forked session's
        # first result carries turns an earlier session already reported.
        self._resumed = bool(
            getattr(self._base_options, "resume", None)
            or getattr(self._base_options, "continue_conversation", False)
            or getattr(self._base_options, "fork_session", False)
        )
        self._usage = _usage.ClaudeResults(resumed=self._resumed)

        # HTTP client for lease + release
        self._owned_http = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=10.0)

        # Populated on __aenter__
        self._dir: Path | None = None      # shared dir path
        self._is_first_holder = False      # we were the one who leased
        self._is_poll_leader = False       # we run the token poll task
        self._lease_id: str | None = None
        # Lease ID currently backing the running Claude CLI subprocess; stays
        # pinned to Account A while `_pending_cold_restart` is True even after
        # the heartbeat advances `self._lease_id` to the leader's new Account B.
        self._running_lease_id: str | None = None
        self._lease_account: str | None = None
        self._lease_account_id: int | None = None
        self._lease_request_id: str | None = None
        self._token_expires_at: float = 0.0
        self._sdk_inited = False
        self._poll_task: asyncio.Task | None = None
        self._health_task: asyncio.Task | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._key_rejected = False
        self._lease_ended_error: PoolLeaseEndedError | None = None
        self._lease_ended_event = asyncio.Event()
        self._swap_lock = asyncio.Lock()
        self._in_receive = False
        self._awaiting_response = False
        self._last_session_id: str | None = getattr(self._base_options, "resume", None)
        self._pending_cold_swap_reason: str | None = None
        self._pending_cold_swap_lease_gone = False
        self._pending_cold_restart = False
        self._restart_left_to_query = False
        self._cold_swap_trigger = asyncio.Event()
        self._cold_swaps_done = 0
        self._carried_usage: dict | None = None
        self._egress_info: dict | None = None
        self._egress_proxy: _egress_proxy.LocalEgressProxy | None = None
        # Per-lease isolated CLAUDE_CONFIG_DIR subdirectory under `self._dir`
        # so swapped accounts never share statsig/telemetry/cache or macOS
        # Keychain hash slots (RT-I3 / P2-5).
        self._config_dir: Path | None = None
        # Set by a health swap to interrupt the poll loop's (possibly
        # multi-hour) sleep so it reschedules against the NEW account's token
        # expiry — otherwise a swap to a shorter-lived token could expire
        # unnoticed mid-sleep.
        self._poll_wake = asyncio.Event()
        # Cooperative shutdown signal for background HTTP loops so exiting
        # never hard-cancels an in-flight `httpx` call on a caller-shared pool.
        self._stop_event = asyncio.Event()

    # ============================================================ lifecycle
    async def __aenter__(self) -> "PooledClient":
        self._lease_ended_error = None
        self._lease_ended_event.clear()
        self._awaiting_response = False
        self._pending_cold_swap_reason = None
        self._pending_cold_swap_lease_gone = False
        self._pending_cold_restart = False
        self._restart_left_to_query = False
        self._cold_swap_trigger.clear()
        self._cold_swaps_done = 0
        self._carried_usage = None
        self._egress_info = None
        self._config_dir = None
        self._running_lease_id = None
        self._last_session_id = getattr(self._base_options, "resume", None)
        key = dir_key(
            pool_url=self._pool_url,
            api_key=self._api_key,
            provider="claude",
            user_id=self._user_id,
            required_model=self._required_model,
            required_features=self._required_features,
            allow_account_swap=self._allow_account_swap,
            swap_mode=self._swap_mode,
        )
        await sweep_stale_dirs_once()
        self._dir = shared_dir(key)
        opt_cwd = getattr(self._base_options, "cwd", None)
        extra_args = getattr(self._base_options, "extra_args", None) or {}
        explicit_settings: list[str] = []
        opt_settings = getattr(self._base_options, "settings", None)
        if isinstance(opt_settings, str) and opt_settings.strip():
            explicit_settings.append(opt_settings)
        extra_settings = extra_args.get("settings")
        if isinstance(extra_settings, str) and extra_settings.strip():
            explicit_settings.append(extra_settings)
        setting_sources = getattr(self._base_options, "setting_sources", None)
        if "setting-sources" in extra_args:
            setting_sources = extra_args["setting-sources"] or ""
        elif setting_sources is None and getattr(self._base_options, "skills", None) is not None:
            setting_sources = ("user", "project")
        self._opt_cwd: Path | None = Path(opt_cwd) if opt_cwd else None
        self._setting_sources: Any = setting_sources
        self._explicit_settings: list[str] = list(explicit_settings)
        config_err = check_claude_settings_conflicts(
            self._dir,
            cwd=self._opt_cwd,
            setting_sources=self._setting_sources,
            explicit_settings=self._explicit_settings,
        )
        if config_err:
            if self._owned_http:
                with contextlib.suppress(Exception):
                    await self._http.aclose()
            raise PoolError("ConfigConflict", config_err)

        try:
            await self._join_or_acquire_lease()
        except BaseException:
            if self._owned_http:
                with contextlib.suppress(Exception):
                    await self._http.aclose()
            raise

        try:
            # Give each lease its own isolated CLAUDE_CONFIG_DIR subdirectory under
            # `self._dir` so swapped accounts never share local statsig/telemetry/
            # cache files or macOS Keychain slot hashes (RT-I3 / P2-5). Inside the
            # `try:` block so any filesystem error cleanly releases the lease.
            self._config_dir = self._prepare_lease_config_dir(self._lease_id)
            self._base_options.env["CLAUDE_CONFIG_DIR"] = str(self._config_dir)
            # The SDK overlays options.env on os.environ. Removing an option
            # alone would expose the parent's endpoint or credentials again.
            for k in (*POOL_ENV_VARS, *CLAUDE_BYPASS_ENV_VARS):
                if k in os.environ:
                    self._base_options.env[k] = ""
                else:
                    self._base_options.env.pop(k, None)

            await self._sync_egress_proxy()
            self._check_egress_settings_conflict()
            opts = copy.copy(self._base_options)
            opts.env = dict(self._base_options.env or {})
            self._apply_egress_env(opts.env)
            ClaudeSDKClient.__init__(self, options=opts)
            self._sdk_inited = True
            await ClaudeSDKClient.__aenter__(self)
            self._running_lease_id = self._lease_id
        except BaseException:
            # __aexit__ never runs for a failed __aenter__, so hand the lease
            # back here. No error is reported: a local failure isn't the
            # account's fault.
            if self._egress_proxy is not None:
                with contextlib.suppress(Exception):
                    await self._egress_proxy.aclose()
                self._egress_proxy = None
            await asyncio.shield(self._leave_lease(None))
            if self._owned_http:
                with contextlib.suppress(Exception):
                    await self._http.aclose()
            raise

        if self._is_poll_leader:
            self._start_leader_tasks()
        # Every holder runs the heartbeat — cheap, and takes over
        # leadership if the current leader crashed.
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        return self

    def _start_leader_tasks(self) -> None:
        """The poll leader owns two background tasks: token rotation
        (`_poll_loop`) and health-driven account swap (`_health_loop`).
        Idempotent — a heartbeat promotion or re-entry won't double-spawn."""
        if self._poll_task is None:
            self._poll_task = asyncio.create_task(self._poll_loop())
        if self._health_task is None:
            self._health_task = asyncio.create_task(self._health_loop())

    async def __aexit__(self, exc_type, exc, tb) -> None:
        # Signal background HTTP loops to stop cooperatively so exiting does
        # not cancel in-flight `httpcore` requests on a caller-shared client.
        self._stop_event.set()
        self._poll_wake.set()
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._heartbeat_task
            self._heartbeat_task = None
        for attr in ("_poll_task", "_health_task"):
            t = getattr(self, attr, None)
            if t is not None:
                if not t.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(t), timeout=2.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await t
                setattr(self, attr, None)

        if self._sdk_inited:
            try:
                await ClaudeSDKClient.__aexit__(self, exc_type, exc, tb)
            except Exception:
                log.exception("SDK __aexit__ failed")

        await shielded_cleanup(
            self._egress_proxy.aclose() if self._egress_proxy is not None else None,
            self._leave_lease(exc),
            self._http.aclose() if self._owned_http else None,
        )
        self._egress_proxy = None

    def _raise_if_lease_ended(self) -> None:
        if self._lease_ended_error is not None:
            raise self._lease_ended_error

    def _note_message_session_id(self, message: Any) -> None:
        sid = getattr(message, "session_id", None)
        if not sid:
            data = getattr(message, "data", None)
            if isinstance(data, dict):
                sid = data.get("session_id") or data.get("sessionId")
        if isinstance(sid, str) and sid.strip():
            self._last_session_id = sid.strip()

    async def _flush_pending_cold_swap(self) -> None:
        """Apply any deferred cold-swap or non-leader restart before a new query."""
        if self._swap_mode == "cold" and self._pending_cold_swap_reason is not None:
            reason = self._pending_cold_swap_reason
            lease_gone = self._pending_cold_swap_lease_gone
            self._pending_cold_swap_reason = None
            self._pending_cold_swap_lease_gone = False
            self._cold_swap_trigger.clear()
            await self._cold_swap_account(reason=reason, lease_gone=lease_gone)
        elif self._pending_cold_restart:
            self._pending_cold_restart = False
            self._restart_left_to_query = False
            async with self._swap_lock:
                if self._dir is not None and self._lease_id is not None:
                    await self._restart_sdk_client()

    async def query(self, *args: Any, **kwargs: Any) -> Any:
        self._raise_if_lease_ended()
        await self._flush_pending_cold_swap()
        self._raise_if_lease_ended()
        self._awaiting_response = True
        try:
            return await ClaudeSDKClient.query(self, *args, **kwargs)
        except BaseException:
            self._awaiting_response = False
            raise

    async def receive_messages(self) -> AsyncIterator[Any]:
        """`ClaudeSDKClient.receive_messages`, noting each ResultMessage's
        usage on the way past (`receive_response` reads through here too).
        Only what the caller consumes is seen: a result nobody reads isn't
        counted.

        - In `swap_mode="off"`, aborts immediately with `PoolLeaseEndedError`
          when the pool ends the lease.
        - In `swap_mode="cold"` (default), transparently restarts on a fresh
          account with a rewritten UUID `sessionId` transcript when a lease
          ends mid-stream or a turn terminates with an upstream rate-limit/auth
          error, then continues seamlessly."""
        self._raise_if_lease_ended()
        ait = ClaudeSDKClient.receive_messages(self).__aiter__()
        try:
            while True:
                self._raise_if_lease_ended()
                self._in_receive = True
                next_task = asyncio.create_task(ait.__anext__())
                ended_task = asyncio.create_task(self._lease_ended_event.wait())
                wait_tasks: tuple[asyncio.Task[Any], ...] = (next_task, ended_task)
                swap_task: asyncio.Task[Any] | None = None
                if self._swap_mode == "cold":
                    swap_task = asyncio.create_task(self._cold_swap_trigger.wait())
                    wait_tasks = (next_task, ended_task, swap_task)
                try:
                    done, pending = await asyncio.wait(
                        wait_tasks,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except BaseException:
                    for t in wait_tasks:
                        t.cancel()
                    with contextlib.suppress(BaseException):
                        await asyncio.gather(*wait_tasks, return_exceptions=True)
                    raise
                for t in pending:
                    t.cancel()
                with contextlib.suppress(BaseException):
                    await asyncio.gather(*pending, return_exceptions=True)
                if self._lease_ended_error is not None:
                    if next_task in done:
                        with contextlib.suppress(BaseException):
                            next_task.exception()
                    raise self._lease_ended_error
                if swap_task is not None and swap_task in done and next_task not in done:
                    # Urgent cold swap (e.g. 410 lease_gone) woke us mid-stream.
                    reason = self._pending_cold_swap_reason or "lease gone"
                    lease_gone = self._pending_cold_swap_lease_gone
                    self._pending_cold_swap_reason = None
                    self._pending_cold_swap_lease_gone = False
                    self._cold_swap_trigger.clear()
                    swapped = await self._cold_swap_account(reason=reason, lease_gone=lease_gone)
                    if swapped:
                        aclose = getattr(ait, "aclose", None)
                        if aclose is not None:
                            with contextlib.suppress(Exception):
                                await aclose()
                        await ClaudeSDKClient.query(self, self._cold_swap_continue_prompt)
                        self._awaiting_response = True
                        ait = ClaudeSDKClient.receive_messages(self).__aiter__()
                    continue
                try:
                    message = next_task.result()
                except StopAsyncIteration:
                    self._awaiting_response = False
                    break
                self._note_message_session_id(message)
                try:
                    if isinstance(message, ResultMessage):
                        self._usage.observe_message(message)
                    elif _ConversationReset and isinstance(message, _ConversationReset):
                        self._usage.reset()
                except Exception as e:  # noqa: BLE001
                    log.debug("usage: message not counted (%s)", e)

                # Cold-swap automatic recovery when an upstream rate-limit/auth
                # error aborts a long-running turn mid-task.
                if (
                    self._swap_mode == "cold"
                    and isinstance(message, ResultMessage)
                    and getattr(message, "is_error", False)
                    and self._cold_swaps_done < self._max_cold_swaps
                    and looks_like_rate_limit_or_auth_error(getattr(message, "result", None))
                ):
                    err_text = str(getattr(message, "result", "") or "")[:500]
                    code = "401" if ("401" in err_text or "auth" in err_text.lower()) else "RateLimit"
                    # If the poll leader already rotated shared meta to a new
                    # lease while our subprocess was still running the old one,
                    # do NOT report Account A's error against healthy Account B
                    # or trigger a cascading swap — just adopt the leader's lease.
                    meta_lease = None
                    if self._dir is not None:
                        with contextlib.suppress(Exception):
                            async with locked_meta(self._dir) as _m:
                                meta_lease = _m.lease_id
                    running_lid = self._running_lease_id or self._lease_id
                    stale_follower = (
                        self._pending_cold_restart
                        or (meta_lease is not None and running_lid is not None and meta_lease != running_lid)
                    )
                    if stale_follower:
                        async with self._swap_lock:
                            if self._dir is not None:
                                with contextlib.suppress(Exception):
                                    async with locked_meta(self._dir) as _m:
                                        if _m.lease_id is not None:
                                            self._lease_id = _m.lease_id
                                            self._lease_account = _m.account
                                            self._lease_account_id = _m.account_id
                                            self._token_expires_at = _m.token_expires_at
                                            if isinstance(_m.egress, dict) or _m.egress is None:
                                                self._egress_info = _m.egress
                            await self._restart_sdk_client()
                            self._pending_cold_restart = False
                            swapped = True
                    else:
                        with contextlib.suppress(Exception):
                            await self.report_error(code, err_text)
                        swapped = await self._cold_swap_account(reason=err_text or code, lease_gone=False)
                    if swapped:
                        aclose = getattr(ait, "aclose", None)
                        if aclose is not None:
                            with contextlib.suppress(Exception):
                                await aclose()
                        await ClaudeSDKClient.query(self, self._cold_swap_continue_prompt)
                        self._awaiting_response = True
                        ait = ClaudeSDKClient.receive_messages(self).__aiter__()
                        continue
                if isinstance(message, ResultMessage):
                    self._awaiting_response = False
                # Clear `_in_receive` across `yield` so callers like
                # `receive_response()` that return early on `ResultMessage`
                # (leaving this generator suspended until GC) don't block
                # subsequent health swaps.
                self._in_receive = False
                yield message
        finally:
            self._in_receive = False
            self._awaiting_response = False
            aclose = getattr(ait, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()

    def _take_usage(self) -> dict | None:
        """This holder's usage, handed over once: re-entering the client
        starts a fresh SDK session, which must not report this one again."""
        tracker = self._usage
        carried = self._carried_usage
        self._carried_usage = None
        self._usage = _usage.ClaudeResults(resumed=self._resumed)
        try:
            return _usage.merge(carried, tracker.total())
        except Exception as e:  # noqa: BLE001
            log.debug("usage: tally failed (%s)", e)
            return carried

    # ============================================================ lease state
    async def _join_or_acquire_lease(self) -> None:
        assert self._dir is not None
        my_pid = os.getpid()
        # Set once a lease exists server-side: any failure after that (bad
        # bundle, disk write, meta persist, cancellation) releases it rather
        # than leaking it to the TTL reaper.
        new_lease_id: str | None = None
        try:
            async with locked_meta(self._dir) as meta:
                if meta.lease_id and meta.holders:
                    # Active lease already present — reuse it. Read identity +
                    # expiry from meta (the shared source of truth): a prior
                    # health swap may have advanced them past what any earlier
                    # holder saw, and we may be promoted to leader later.
                    self._lease_id = meta.lease_id
                    self._lease_account = meta.account
                    self._lease_account_id = meta.account_id
                    self._token_expires_at = meta.token_expires_at
                    self._egress_info = meta.egress if isinstance(meta.egress, dict) else None
                    # Always append (one entry per __aenter__, not per pid)
                    # so N `async with` in the same pid are refcounted by
                    # N removes on exit.
                    meta.holders.append(my_pid)
                    # If no live leader, take the seat. locked_meta already
                    # cleared dead-pid leaders so poll_leader is either a
                    # live pid or None here.
                    if meta.poll_leader is None:
                        meta.poll_leader = my_pid
                        self._is_poll_leader = True
                    return

                # No live holders → we're the first in. Acquire lease.
                prior_account = meta.account
                prior_account_id = meta.account_id
                had_prior = (
                    meta.lease_id is not None
                    or prior_account_id is not None
                    or prior_account is not None
                )
                if meta.lease_id:
                    # Every holder of the previous lease died without
                    # releasing it. It still counts against the account
                    # until the reaper ends it; release it now (best effort:
                    # it may be gone already).
                    stale, meta.lease_id = meta.lease_id, None
                    with contextlib.suppress(Exception):
                        await self._delete_lease(stale, None)
                lease = await self._post_lease(
                    self._request_id_req or self._lease_rid.value,
                )
                new_lease_id = lease["lease_id"]
                bundle = lease.get("credentials") or {}
                if not bundle.get("access_token"):
                    raise PoolUpstreamError(
                        "MissingBundle",
                        "lease response did not include a credentials bundle",
                    )
                new_account = lease.get("account")
                new_account_id = lease.get("pool_account_id")
                changed_account = had_prior and (
                    (prior_account_id != new_account_id
                     if prior_account_id is not None and new_account_id is not None
                     else (prior_account is None or prior_account != new_account))
                )
                self._write_lease_files(lease, bundle, account_changed=changed_account)
                self._lease_id = new_lease_id
                self._lease_account = new_account
                self._lease_account_id = new_account_id
                self._lease_request_id = lease.get("request_id")
                self._token_expires_at = float(
                    bundle.get("expires_at") or lease.get("token_expires_at") or 0.0
                )
                self._egress_info = lease.get("egress") if isinstance(lease.get("egress"), dict) else None
                meta.lease_id = self._lease_id
                meta.account = self._lease_account
                meta.account_id = self._lease_account_id
                meta.token_expires_at = self._token_expires_at
                meta.egress = self._egress_info
                meta.holders = [my_pid]
                meta.poll_leader = my_pid
                # A new shared session: drop a crashed predecessor's tally.
                meta.started_at = time.time()
                meta.usage = None
                self._is_first_holder = True
                self._is_poll_leader = True
        except BaseException:
            if new_lease_id is not None:
                await asyncio.shield(self._delete_lease(new_lease_id, None))
            raise

    async def _leave_lease(self, exc: BaseException | None) -> None:
        if self._dir is None or self._lease_id is None:
            return
        my_pid = os.getpid()
        last_out = False
        lease_id_to_release: str | None = None
        mine = self._take_usage()
        usage: dict | None = None

        async with locked_meta(self._dir) as meta:
            if meta.holders:
                # Drop our pid. If this PooledClient instance was a
                # repeat-in-same-process (same pid, multiple async with),
                # we only remove one occurrence.
                try:
                    meta.holders.remove(my_pid)
                except ValueError:
                    pass
            # Every holder runs its own SDK session on the one lease; the
            # shared tally is how the last one out reports them all.
            meta.usage = _usage.merge(meta.usage, mine)
            # If we were the poll leader, hand leadership off. The next
            # heartbeat in a surviving holder will elect itself and start
            # its own poll_loop. Guard on self._is_poll_leader: with two
            # instances in the SAME process (identical pid), a departing
            # NON-leader must not clear the live leader's seat — that would
            # trigger a spurious promotion and leave two leaders both running
            # _swap_account.
            if meta.poll_leader == my_pid and self._is_poll_leader:
                meta.poll_leader = None
            if not meta.holders:
                lease_id_to_release = meta.lease_id
                usage = meta.usage
                last_out = True

        if last_out and lease_id_to_release is not None:
            await self._delete_lease(lease_id_to_release, exc, usage=usage)
            await cleanup_dir_if_released(self._dir, lease_id_to_release)

    # ============================================================ heartbeat
    async def _heartbeat_loop(self, interval_s: float = 30.0) -> None:
        """Every tick a non-leader holder (a) re-syncs its cached lease state
        from meta and (b) promotes itself if the poll leader is gone.

        The re-sync is what keeps a non-leader honest after the leader
        health-swaps the shared lease: without it `self._lease_id` (hence
        `.account`, `report_error`, and a future promotion) would stay pinned to
        a released old lease.
        """
        try:
            while True:
                await asyncio.sleep(jittered(interval_s))
                if self._is_poll_leader or self._dir is None:
                    continue

                my_pid = os.getpid()
                promoted = False
                async with locked_meta(self._dir) as meta:
                    # Track the shared lease (a leader's health swap advances it
                    # past our cache). Guard on non-None so we never clobber a
                    # live cache with a torn/empty meta.
                    if meta.lease_id is not None:
                        lease_changed = bool(self._lease_id and meta.lease_id != self._lease_id)
                        token_updated = (
                            meta.lease_id == self._lease_id
                            and meta.token_expires_at
                            and meta.token_expires_at != self._token_expires_at
                        )
                        self._lease_id = meta.lease_id
                        self._lease_account = meta.account
                        self._lease_account_id = meta.account_id
                        self._token_expires_at = meta.token_expires_at
                        if isinstance(meta.egress, dict) or meta.egress is None:
                            self._egress_info = meta.egress
                        # A cold swap restarts the CLI; so must a hot one whose
                        # new account is on the other side of the egress
                        # boundary (or a lease bound mid-way): only a new
                        # subprocess gets the proxy env added or removed.
                        if (lease_changed and self._swap_mode == "cold") or self._egress_boundary_changed():
                            self._pending_cold_restart = True
                        if not self._pending_cold_restart:
                            self._follow_lease_in_place(
                                lease_changed=lease_changed, token_updated=bool(token_updated),
                            )
                            self._running_lease_id = self._lease_id
                        # Else the running CLI is still the previous account's
                        # until its restart, which lays out the new lease's dir
                        # and egress: its remaining requests must neither leave
                        # through the new account's proxy nor carry its tokens.
                    # locked_meta already cleared dead-leader pids.
                    if meta.poll_leader is None and my_pid in (meta.holders or []):
                        meta.poll_leader = my_pid
                        promoted = True
                if (self._pending_cold_restart and not self._restart_left_to_query
                        and not self._in_receive and not self._awaiting_response):
                    self._pending_cold_restart = False
                    try:
                        async with self._swap_lock:
                            if self._dir is not None and self._lease_id is not None:
                                await self._restart_sdk_client()
                    except Exception as e:  # noqa: BLE001
                        # e.g. ConfigConflict: the next query() re-runs the
                        # restart and raises it to the caller, rather than this
                        # task dying and the caller seeing "not connected".
                        log.warning("heartbeat: restart failed, retrying on next query: %s", e)
                        self._pending_cold_restart = True
                        self._restart_left_to_query = True
                if promoted:
                    self._is_poll_leader = True
                    self._start_leader_tasks()
                    log.info("heartbeat: promoted self to poll leader")
                    return   # heartbeat's job done
        except asyncio.CancelledError:
            return

    def _follow_lease_in_place(self, *, lease_changed: bool, token_updated: bool) -> None:
        """Hand a non-leader's running CLI the shared lease's current state
        without restarting it (no restart pending: same lease, or a hot swap
        within the same egress mode)."""
        if self._config_dir is not None and self._config_dir != self._dir:
            if lease_changed:
                # Hot swap: the full account identity, so tokens and
                # .claude.json never mix across accounts.
                with contextlib.suppress(OSError):
                    self._mirror_auth_files_to_config_dir(self._config_dir)
            elif token_updated:
                # Same-lease refresh: only .credentials.json, so the running
                # CLI's own .claude.json edits stay intact.
                with contextlib.suppress(OSError):
                    self._mirror_auth_files_to_config_dir(
                        self._config_dir, files=(".credentials.json",),
                    )
        if self._egress_proxy is not None and isinstance(self._egress_info, dict):
            self._egress_proxy.update_egress(self._egress_info, close_tunnels=lease_changed)

    # ============================================================ poll
    async def _poll_loop(self) -> None:
        """Periodically ask the pool for a fresh access_token and rewrite
        the shared .credentials.json in place. The CLI atomically picks
        up the new access_token on its next read.

        Poll schedule: wake up 10 min before current expiry (or 60s if
        already in the window), hit the pool, rewrite file, repeat. We
        do NOT rotate the refresh_token field on disk — the authoritative
        refresh_token lives pool-side; the one in the file is a
        best-effort fallback for when the pool can't be reached.
        """
        try:
            while not self._stop_event.is_set():
                self._poll_wake.clear()
                if self._stop_event.is_set():
                    return
                # Wake ~10 min before expiry (min 60s), or a fixed cadence when
                # the lease has no usable expiry — shared with the CLI + codex
                # so the three schedulers can't drift (see next_refresh_sleep).
                sleep_s = next_refresh_sleep(self._token_expires_at, time.time())
                # Interruptible sleep: a health swap sets _poll_wake so we
                # recompute the schedule against the NEW (possibly much shorter)
                # token expiry instead of oversleeping on the old account's.
                woke_early = True
                try:
                    await asyncio.wait_for(self._poll_wake.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    woke_early = False
                if self._stop_event.is_set():
                    return
                if woke_early:
                    # Swap advanced self._token_expires_at; reschedule, don't
                    # burn a poll on the freshly-written token.
                    continue

                if self._dir is None or self._lease_id is None:
                    return

                lease_id_before = self._lease_id
                try:
                    await self._pull_token()
                except (PoolAuthError, PoolLeaseEndedError):
                    return  # key rejected or lease ended; maintenance stopped
                except Exception as e:  # noqa: BLE001
                    # If a swap rotated us mid-poll, this failure is just the
                    # OLD lease's 410 — don't clobber the new expiry the swap
                    # already set (that would force a pointless refresh 60s on).
                    if self._lease_id != lease_id_before:
                        continue
                    log.warning("lease token poll failed: %s", e)
                    # Try again in 30s; a transient 5xx / network blip
                    # shouldn't tear down the agent.
                    self._token_expires_at = time.time() + 60.0
                    continue
        except asyncio.CancelledError:
            return

    async def _pull_token(self) -> bool:
        """POST /token and install the answer in the shared credentials file.

        False when the answer can't be installed; raises whatever the POST
        raises. Shared by the scheduled poll and the health loop's catch-up
        (`_on_healthy`)."""
        lease_id_before = self._lease_id
        new = await self._post_poll_token()

        # A health-driven swap may have rotated us onto a different
        # lease/account while this poll was in flight. The token we
        # just fetched belongs to the OLD lease; writing it onto the
        # NEW account's shared credentials file would clobber the swap.
        if self._lease_id != lease_id_before:
            return False

        new_access = new.get("access_token")
        new_exp = float(new.get("token_expires_at") or 0.0)
        if not new_access or not new_exp:
            # Field names only: the body carries the access token.
            log.warning("lease token poll returned an incomplete "
                        "response (fields: %s)", sorted(new))
            return False

        # Rewrite shared .credentials.json AND only the current lease's active
        # generation subdir (plus leader's own dir if distinct in hot-swap mode)
        # so stale historical generation dirs are never overwritten with a newer
        # account's access token.
        try:
            _patch_access_token(self._dir, new_access, new_exp)
            patched_dirs: set[Path] = set()
            active_gen = self._lease_config_dir_path(self._lease_id)
            for cand_dir in (self._config_dir, active_gen):
                if cand_dir is None or cand_dir == self._dir or not cand_dir.is_dir():
                    continue
                resolved = cand_dir.resolve()
                if resolved not in patched_dirs:
                    _patch_access_token(cand_dir, new_access, new_exp)
                    patched_dirs.add(resolved)
        except OSError as e:
            log.warning("failed to update .credentials.json: %s", e)
            return False

        self._token_expires_at = new_exp
        with contextlib.suppress(Exception):
            async with locked_meta(self._dir) as meta:
                if meta.lease_id == self._lease_id:
                    meta.token_expires_at = new_exp
        if isinstance(new.get("egress"), dict):
            await self._update_egress_info(new["egress"])
        log.debug(
            "rotated access_token for lease %s (exp=%s)",
            self._lease_id, new_exp,
        )
        return True

    async def _post_poll_token(self) -> dict:
        assert self._lease_id is not None
        r = await self._http.post(
            f"{self._pool_url}/credentials/lease/{self._lease_id}/token",
            headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-claude")},
        )
        if r.status_code in (401, 403):
            self._on_key_rejected(r.status_code)
            raise PoolAuthError(f"HTTP{r.status_code}", "authorization failed")
        if r.status_code >= 400:
            detail = _detail_or_text(r)
            code = str(detail.get("code") or f"HTTP{r.status_code}")
            msg = str(detail.get("message") or r.text[:500])
            if not self._allow_account_swap and r.status_code in (404, 410):
                await self._on_lease_gone({
                    "healthy": False,
                    "state": "gone",
                    "lease_gone": True,
                    "status_code": r.status_code,
                    "reason": msg or f"lease gone ({r.status_code})",
                })
                raise self._lease_ended_error or PoolLeaseEndedError(code, msg)
            raise PoolUpstreamError(code, msg)
        return r.json()

    # ============================================================ health swap
    async def _health_loop(self) -> None:
        """Leader-only: watch the lease's account health and swap to a fresh
        account when the pool marks the current one unhealthy — quota COOLING,
        or INVALID after a revoked / auth-expired credential (see the server's
        usage-probe recovery). Reuses the same `HealthWatcher` the `sp-claude`
        CLI uses; the running `claude` subprocess re-reads `.credentials.json`
        on its next request, so the swap is transparent to the caller.

        This is what closes the "healthy-looking lease but its token is dead
        upstream" gap: without it a PooledClient would 401 for the rest of the
        session with no way to recover.
        """
        watcher = HealthWatcher(
            fetch=self._fetch_health,
            on_unhealthy=self._on_unhealthy,
            on_healthy=self._on_healthy,
            interval_s=self._health_interval_s,
            stop_event=self._stop_event,
        )
        try:
            await watcher.run()
        except asyncio.CancelledError:
            return

    async def _fetch_health(self) -> dict:
        lease_id = self._lease_id
        if self._dir is None or lease_id is None:
            return {"healthy": True}
        r = await self._http.get(
            f"{self._pool_url}/credentials/lease/{lease_id}/health",
            headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-claude")},
        )
        if r.status_code in (401, 403):
            self._on_key_rejected(r.status_code)
        # 404 (unknown lease) / 410 (lease ended) → HealthWatcher recovers by
        # re-leasing (lease_gone); 401/403 stop it. Other non-2xx are logged +
        # retried.
        r.raise_for_status()
        return r.json()

    def _on_key_rejected(self, status: int) -> None:
        """The pool answered 401/403: our API key is revoked, expired or wrong,
        and no retry will fix that. Stop the background loops (poll, health,
        heartbeat) instead of polling a dead key forever. A no-op until
        __aenter__ has started them (the failing call raises to the caller)."""
        tasks = [t for t in (self._poll_task, self._health_task,
                             self._heartbeat_task) if t is not None]
        if self._key_rejected or not tasks:
            return
        self._key_rejected = True
        log.error("API key rejected by the pool (%s) — stopping lease "
                  "maintenance", status)
        self._stop_event.set()
        self._poll_wake.set()
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()

    async def _on_healthy(self, health: dict) -> None:
        """The account is fine, but the pool may have rotated its token —
        every lease on it shares one — revoking the copy in our credentials
        file. Nothing else would notice: the SDK's output is never watched
        for 401s, and the scheduled poll sleeps until OUR token's expiry."""
        if self._dir is None or self._lease_id is None:
            return
        if "egress" in health:
            if isinstance(health["egress"], dict):
                await self._update_egress_info(health["egress"])
            elif health["egress"] is None and self._egress_proxy is not None:
                self._egress_info = None
                self._egress_proxy.set_passthrough(True, close_tunnels=True)
                if self._dir is not None:
                    with contextlib.suppress(Exception):
                        async with locked_meta(self._dir) as meta:
                            if meta.lease_id == self._lease_id:
                                meta.egress = None
        ours = {"lease_id": self._lease_id,
                "token_expires_at": self._token_expires_at}
        if not token_is_stale(ours, health):
            return
        log.info("pool rotated %s's token; pulling the current one",
                 self._lease_account)
        try:
            await self._pull_token()
        except (PoolAuthError, PoolLeaseEndedError):
            return  # key rejected or lease ended; maintenance stopped
        except Exception as e:  # noqa: BLE001
            # The next health tick sees the same mismatch and tries again.
            log.warning("pulling the rotated token failed: %s", e)

    async def _on_lease_gone(self, health: dict) -> None:
        """Fixed-account mode received 410/404 (lease ended on server).

        Without mid-session swap, the session cannot re-lease a replacement
        account. Record `PoolLeaseEndedError`, wake/abort any in-flight
        `receive_messages()` / `query()` call, stop background maintenance, and
        interrupt the underlying SDK subprocess so long-running jobs stop
        promptly instead of continuing on a dead lease.
        """
        reason = str(health.get("reason") or "lease ended on the pool")
        if self._lease_ended_error is None:
            self._lease_ended_error = PoolLeaseEndedError("LeaseEnded", reason)
            self._lease_ended_event.set()
            log.error(
                "lease %s on account %s ended (%s) while mid-session account swap "
                "is disabled (allow_account_swap=False / %s) — stopping session",
                self._lease_id, self._lease_account, reason, NO_SWAP_ENV_VAR,
            )
        self._stop_event.set()
        self._poll_wake.set()
        current = asyncio.current_task()
        if self._heartbeat_task is not None and self._heartbeat_task is not current:
            self._heartbeat_task.cancel()
        if self._sdk_inited:
            with contextlib.suppress(Exception):
                await self.interrupt()

    async def _on_unhealthy(self, health: dict) -> Any:
        if not self._allow_account_swap:
            if health.get("lease_gone"):
                await self._on_lease_gone(health)
                return STOP_WATCHING
            reason = str(health.get("reason") or "unhealthy")
            if self._swap_disabled_logged_lease != self._lease_id:
                self._swap_disabled_logged_lease = self._lease_id
                log.warning(
                    "account %s became unhealthy (%s); mid-session account swap "
                    "is disabled (allow_account_swap=False / %s) — open a new "
                    "PooledClient session for a fresh account",
                    self._lease_account, reason, NO_SWAP_ENV_VAR,
                )
            return None
        reason = str(health.get("reason") or "unhealthy")
        lease_gone = bool(health.get("lease_gone"))
        if self._swap_mode == "cold":
            if self._in_receive or self._awaiting_response:
                # Avoid killing the subprocess mid-query/mid-sentence on
                # proactive cooling; apply the clean cold-restart at the turn
                # boundary (or wake immediately if the lease is already gone).
                self._pending_cold_swap_reason = reason
                self._pending_cold_swap_lease_gone = (
                    self._pending_cold_swap_lease_gone or lease_gone
                )
                if lease_gone:
                    self._cold_swap_trigger.set()
                return None
            await self._cold_swap_account(reason=reason, lease_gone=lease_gone)
            return None
        await self._swap_account(reason=reason, lease_gone=lease_gone)
        return None

    def _egress_boundary_changed(self) -> bool:
        """True when a hot swap crossed between a proxied account and an
        unbound account — requires restarting the subprocess so HTTPS_PROXY
        cannot leak the host IP or stay stuck on a revoked egress token."""
        had_proxy = self._egress_proxy is not None
        want_proxy = (
            not _egress_proxy.egress_disabled_by_env(os.environ)
            and _egress_proxy.is_valid_egress_payload(self._egress_info)
        )
        return had_proxy != want_proxy

    async def _sync_egress_proxy(self) -> None:
        """Start, update, or stop the local split-routing egress proxy to match
        `self._egress_info`."""
        use_egress = _egress_proxy.require_egress_or_raise(
            self._egress_info, env=os.environ,
        )
        if not use_egress:
            if self._egress_proxy is not None:
                with contextlib.suppress(Exception):
                    await self._egress_proxy.aclose()
                self._egress_proxy = None
            return
        assert self._egress_info is not None
        if self._egress_proxy is not None:
            self._egress_proxy.update_egress(self._egress_info, close_tunnels=True)
            return
        proxy = _egress_proxy.LocalEgressProxy(self._egress_info, ambient_env=os.environ)
        await proxy.start()
        self._egress_proxy = proxy

    def _check_egress_settings_conflict(self) -> None:
        if self._egress_proxy is None or self._dir is None:
            return
        egress_cfg_err = check_claude_settings_conflicts(
            self._config_dir or self._dir,
            cwd=getattr(self, "_opt_cwd", None),
            setting_sources=getattr(self, "_setting_sources", None),
            explicit_settings=getattr(self, "_explicit_settings", ()),
            check_egress_proxy=True,
            egress_domains=(self._egress_info or {}).get("domains"),
        )
        if egress_cfg_err:
            raise PoolError("ConfigConflict", egress_cfg_err)

    def _apply_egress_env(self, target_env: dict[str, str]) -> None:
        # `ClaudeSDKClient` overlays `options.env` onto `os.environ`, so
        # stripping only `target_env` would still leak an enclosing `sp-claude`'s
        # `HTTPS_PROXY=http://sp:...@127.0.0.1:N` from `os.environ` onto an
        # unbound child. Preserve any explicit non-sp-local proxy that the
        # caller intentionally set in `target_env` (`options.env`), while
        # masking (`""`) or restoring host proxy for parent `sp-claude` vars.
        explicit_caller_proxies = {
            k: v for k, v in target_env.items()
            if k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy")
            and v
            and not _egress_proxy.is_sp_local_egress_proxy(v)
        }
        combined = {**os.environ, **target_env}
        cleaned = _egress_proxy.strip_parent_sub_pool_proxy_env(combined)
        proxy_keys = (
            "HTTPS_PROXY", "https_proxy",
            "HTTP_PROXY", "http_proxy",
            "ALL_PROXY", "all_proxy",
            "NO_PROXY", "no_proxy",
            _egress_proxy.AMBIENT_PROXY_SAVED_ENV_VAR,
            _egress_proxy.AMBIENT_HTTPS_PROXY_ENV_VAR,
            _egress_proxy.AMBIENT_HTTP_PROXY_ENV_VAR,
            _egress_proxy.AMBIENT_ALL_PROXY_ENV_VAR,
            _egress_proxy.AMBIENT_NO_PROXY_ENV_VAR,
        )
        parent_had_egress = (
            combined.get(_egress_proxy.AMBIENT_PROXY_SAVED_ENV_VAR) == "1"
            or any(_egress_proxy.is_sp_local_egress_proxy(combined.get(k)) for k in proxy_keys[:6])
        )
        if parent_had_egress:
            for k in proxy_keys:
                if k in explicit_caller_proxies:
                    target_env[k] = explicit_caller_proxies[k]
                elif k in cleaned and cleaned[k]:
                    target_env[k] = cleaned[k]
                elif k in os.environ:
                    target_env[k] = ""
                else:
                    target_env.pop(k, None)
        if self._egress_proxy is not None:
            overrides = self._egress_proxy.env_overrides(
                {**os.environ, **target_env},
                sync_tz=_egress_proxy.should_sync_tz(os.environ),
                sync_locale=_egress_proxy.should_sync_locale(os.environ),
            )
            target_env.update(overrides)

    async def _update_egress_info(self, egress_data: dict) -> None:
        if not _egress_proxy.is_valid_egress_payload(egress_data):
            return
        self._egress_info = egress_data
        if self._egress_proxy is not None:
            self._egress_proxy.update_egress(egress_data)
        if self._dir is not None:
            with contextlib.suppress(Exception):
                async with locked_meta(self._dir) as meta:
                    if meta.lease_id == self._lease_id:
                        meta.egress = egress_data

    def _lease_config_dir_path(self, lease_id: str | None) -> Path:
        assert self._dir is not None
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", (lease_id or "default").strip())[:48] or "default"
        return self._dir / "generations" / f"lease-{safe}"

    def _mirror_auth_files_to_config_dir(
        self, dst: Path, *, files: tuple[str, ...] = (".credentials.json", ".claude.json"),
    ) -> None:
        assert self._dir is not None
        dst.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(dst, 0o700)
        for fname in files:
            src_f = self._dir / fname
            if not src_f.is_file():
                continue
            dst_f = dst / fname
            fd, tmp_name = tempfile.mkstemp(dir=str(dst), prefix=f".{fname}.")
            tmp = Path(tmp_name)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as out_f:
                    out_f.write(src_f.read_bytes())
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            os.replace(tmp, dst_f)

    def _prepare_lease_config_dir(self, lease_id: str | None) -> Path:
        dst = self._lease_config_dir_path(lease_id)
        self._mirror_auth_files_to_config_dir(dst)
        return dst

    def _copy_cloned_session_into(self, src_root: Path, dst_root: Path, new_sid: str) -> None:
        """Copy ONLY the sanitized cloned transcript `<new_sid>.jsonl` (plus its
        companion dir and `todos/<new_sid>*`) from `src_root` into `dst_root`."""
        src_proj = src_root / "projects"
        if src_proj.is_dir():
            with contextlib.suppress(OSError):
                for sub in src_proj.iterdir():
                    if not sub.is_dir():
                        continue
                    cand = sub / f"{new_sid}.jsonl"
                    if cand.is_file():
                        dst_sub = dst_root / "projects" / sub.name
                        dst_sub.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cand, dst_sub / cand.name)
                        comp = sub / new_sid
                        if comp.is_dir():
                            shutil.copytree(comp, dst_sub / new_sid, dirs_exist_ok=True)
                        break
        src_todos = src_root / "todos"
        if src_todos.is_dir():
            dst_todos = dst_root / "todos"
            with contextlib.suppress(OSError):
                for todo in src_todos.iterdir():
                    if todo.is_file() and new_sid in todo.name:
                        dst_todos.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(todo, dst_todos / todo.name)

    async def _restart_sdk_client(self, *, resume_session_id: str | None = None) -> None:
        """Close the current Claude subprocess (if running), clone its
        transcript under a fresh UUID `sessionId`, rotate to a fresh per-lease
        `CLAUDE_CONFIG_DIR` generation subdir, and start a clean subprocess."""
        if self._sdk_inited:
            with contextlib.suppress(Exception):
                await ClaudeSDKClient.__aexit__(self, None, None, None)
            self._sdk_inited = False
        # Preserve usage accumulated on the previous subprocess before resetting.
        with contextlib.suppress(Exception):
            self._carried_usage = _usage.merge(self._carried_usage, self._usage.total())

        prev_config_dir = self._config_dir
        search_roots = [r for r in (prev_config_dir, self._dir) if r is not None]
        sid = resume_session_id or self._last_session_id
        if not sid and search_roots:
            opt_cwd = getattr(self._base_options, "cwd", None)
            for root in search_roots:
                sid = find_latest_claude_session_id(
                    root, cwd=(str(opt_cwd) if opt_cwd else None),
                )
                if sid:
                    break
        new_sid = (
            clone_claude_session_with_new_id(*search_roots, old_session_id=sid)
            if (sid and search_roots) else None
        )

        # Rotate CLAUDE_CONFIG_DIR to a fresh per-lease subdir (new Keychain slot,
        # clean statsig/telemetry/cache) and carry over ONLY the cloned transcript.
        new_config_dir = self._prepare_lease_config_dir(self._lease_id) if self._dir is not None else None
        if new_sid is not None and new_config_dir is not None:
            for root in search_roots:
                if root != new_config_dir:
                    self._copy_cloned_session_into(root, new_config_dir, new_sid)
        self._config_dir = new_config_dir
        if prev_config_dir is not None and prev_config_dir != new_config_dir and prev_config_dir != self._dir:
            # Default fail-safe (`False`): only remove the previous generation
            # dir when we positively confirm no sibling holders share `self._dir`
            # (otherwise another active holder may still be writing transcripts
            # into `prev_config_dir`; the last holder cleans up `self._dir`).
            safe_to_remove = False
            if self._dir is not None:
                with contextlib.suppress(Exception):
                    async with locked_meta(self._dir) as meta:
                        safe_to_remove = len(meta.holders or []) <= 1
            if safe_to_remove:
                with contextlib.suppress(OSError):
                    shutil.rmtree(prev_config_dir, ignore_errors=True)

        await self._sync_egress_proxy()
        self._check_egress_settings_conflict()
        opts = copy.copy(self._base_options)
        opts.env = dict(self._base_options.env or {})
        if self._config_dir is not None:
            opts.env["CLAUDE_CONFIG_DIR"] = str(self._config_dir)
            self._base_options.env["CLAUDE_CONFIG_DIR"] = str(self._config_dir)
        self._apply_egress_env(opts.env)
        if new_sid is not None:
            opts.resume = new_sid
            if hasattr(opts, "fork_session"):
                opts.fork_session = False
            if hasattr(opts, "continue_conversation"):
                opts.continue_conversation = False
            self._last_session_id = new_sid
            self._resumed = True
        else:
            # Never resume Account A's old session ID on Account B if cloning failed.
            if hasattr(opts, "resume"):
                opts.resume = None
            if hasattr(opts, "continue_conversation"):
                opts.continue_conversation = False
            self._resumed = False
        self._usage = _usage.ClaudeResults(resumed=self._resumed)
        ClaudeSDKClient.__init__(self, options=opts)
        self._sdk_inited = True
        await ClaudeSDKClient.__aenter__(self)
        self._running_lease_id = self._lease_id

    async def _cold_swap_account(self, *, reason: str, lease_gone: bool = False) -> bool:
        """Swap onto a replacement account by cleanly restarting the Claude
        subprocess BEFORE exposing the new account's credentials and identity."""
        async with self._swap_lock:
            if self._cold_swaps_done >= self._max_cold_swaps:
                log.warning(
                    "cold swap cap (%d) reached; staying on %s",
                    self._max_cold_swaps, self._lease_account,
                )
                return False
            swapped = await self._swap_account(
                reason=reason, lease_gone=lease_gone, cold_restart=True,
            )
            if swapped:
                self._cold_swaps_done += 1
            return swapped

    def _write_lease_files(
        self,
        lease: dict,
        bundle: dict,
        *,
        account_changed: bool,
        mirror_to_config_dir: bool = True,
    ) -> None:
        """Atomically sync `.claude.json` and `.credentials.json` for `lease`,
        rolling `.claude.json` back if writing `.credentials.json` fails."""
        assert self._dir is not None
        claude_snap = snapshot_claude_config(self._dir)
        claude_changed = sync_claude_config(
            self._dir, lease, account_changed=account_changed,
        )
        try:
            write_credentials(self._dir, bundle)
            if (
                mirror_to_config_dir
                and self._config_dir is not None
                and self._config_dir != self._dir
                and self._config_dir.is_dir()
            ):
                self._mirror_auth_files_to_config_dir(self._config_dir)
        except BaseException:
            if claude_changed:
                restore_claude_config(self._dir, claude_snap)
            raise

    async def _swap_account(
        self, *, reason: str, lease_gone: bool = False, cold_restart: bool = False,
    ) -> bool:
        """Lease a replacement account and update credentials (either cleanly
        restarting the Claude subprocess when `cold_restart=True`, or rotating
        in place for legacy `swap_mode="hot"`). Only the poll leader runs this.
        Returns True iff a swap actually took place."""
        if self._dir is None or self._lease_id is None:
            return False
        old_lease_id = self._lease_id
        old_account = self._lease_account
        old_account_id = self._lease_account_id
        try:
            lease = await self._post_lease(self._lease_rid.value)
        except PoolError as e:
            log.info("health swap deferred: new lease failed: %s", e)
            return False

        bundle = lease.get("credentials") or {}
        new_lease_id = lease.get("lease_id")
        new_account = lease.get("account")
        new_account_id = lease.get("pool_account_id")
        if not bundle.get("access_token") or not new_lease_id:
            log.warning("health swap: lease response missing bundle; keeping current")
            await self._release_swap_dup(new_lease_id, old_lease_id)
            return False
        same_lease = new_lease_id == old_lease_id
        same_account = (
            same_lease
            or (new_account_id is not None and old_account_id is not None
                and new_account_id == old_account_id)
        )
        if same_lease or (same_account and not lease_gone):
            await self._release_swap_dup(new_lease_id, old_lease_id)
            log.info("health swap: nothing to swap to (still on %s)",
                     old_account)
            return False

        # In cold-restart mode, shut down the old Claude subprocess BEFORE
        # writing the replacement account's credentials/identity to disk so the
        # old process can never read or send the new account's token.
        was_sdk_inited = self._sdk_inited
        if cold_restart and was_sdk_inited:
            with contextlib.suppress(Exception):
                await ClaudeSDKClient.__aexit__(self, None, None, None)
            self._sdk_inited = False

        new_exp = float(
            bundle.get("expires_at") or lease.get("token_expires_at") or 0.0
        )
        committed = False
        adopted_sibling = False
        try:
            async with locked_meta(self._dir) as meta:
                if meta.lease_id and meta.lease_id != old_lease_id:
                    # Another holder sharing this directory already swapped the
                    # lease while we were leasing a replacement. Adopt the
                    # shared lease instead of overwriting it, and release our
                    # duplicate in `finally`.
                    self._lease_id = meta.lease_id
                    self._lease_account = meta.account
                    self._lease_account_id = meta.account_id
                    self._token_expires_at = meta.token_expires_at
                    self._egress_info = meta.egress if isinstance(meta.egress, dict) else None
                    self._poll_wake.set()
                    adopted_sibling = True
                else:
                    changed_account = (old_account_id != new_account_id
                                       if old_account_id is not None and new_account_id is not None
                                       else old_account != new_account)
                    # During cold-swap, NEVER mirror the replacement account's
                    # credentials into the old generation dir (`self._config_dir`)
                    # because sibling holders may still be running on it; the new
                    # generation dir is populated cleanly in `_restart_sdk_client`.
                    self._write_lease_files(
                        lease, bundle,
                        account_changed=changed_account,
                        mirror_to_config_dir=not cold_restart,
                    )
                    new_egress = lease.get("egress") if isinstance(lease.get("egress"), dict) else None
                    meta.lease_id = new_lease_id
                    meta.account = new_account
                    meta.account_id = new_account_id
                    meta.token_expires_at = new_exp
                    meta.egress = new_egress
                    self._lease_id = new_lease_id
                    self._lease_account = new_account
                    self._lease_account_id = new_account_id
                    self._lease_request_id = lease.get("request_id")
                    self._token_expires_at = new_exp
                    self._egress_info = new_egress
                    self._poll_wake.set()
                    committed = True
        finally:
            if not committed:
                await asyncio.shield(self._delete_lease(new_lease_id, None))
                if not adopted_sibling and cold_restart and was_sdk_inited and not self._sdk_inited:
                    # We shut down the old subprocess before the failed write;
                    # schedule a clean restart before the next query so the
                    # client isn't left uninitialized.
                    self._pending_cold_restart = True

        if adopted_sibling:
            need_egress_restart = self._egress_boundary_changed()
            if (cold_restart or need_egress_restart) and was_sdk_inited:
                await self._restart_sdk_client()
            elif self._egress_proxy is not None and isinstance(self._egress_info, dict):
                self._egress_proxy.update_egress(self._egress_info, close_tunnels=True)
            log.info("adopted sibling holder swap %s → %s (lease %s → %s)",
                     old_account, self._lease_account, old_lease_id, self._lease_id)
            return True

        await asyncio.shield(self._delete_lease(old_lease_id, None))
        need_egress_restart = self._egress_boundary_changed()
        if (cold_restart or need_egress_restart) and was_sdk_inited:
            await self._restart_sdk_client()
        elif self._egress_proxy is not None and isinstance(self._egress_info, dict):
            self._egress_proxy.update_egress(self._egress_info, close_tunnels=True)
        log.info("%s account %s → %s (lease %s → %s; reason: %s)",
                 "cold-swapped" if cold_restart else "health-swapped",
                 old_account, new_account, old_lease_id, new_lease_id, reason[:80])
        return True

    async def _release_swap_dup(self, new_lease_id, old_lease_id) -> None:
        """Release a just-acquired lease we decided not to keep (missing bundle
        or same-account), so a deferred swap never leaks it. Shielded so an
        __aexit__ cancel landing on the DELETE can't skip the cleanup."""
        if new_lease_id and new_lease_id != old_lease_id:
            await asyncio.shield(self._delete_lease(new_lease_id, None))

    # ============================================================ HTTP
    async def _post_lease(self, request_id: str) -> dict:
        body: dict[str, Any] = {"provider": "claude", "request_id": request_id}
        wire_request_key: str | None = None
        if self._request_id_req and not self._allow_account_swap:
            # New servers keep the caller's ID for tracing and deduplicate it
            # separately from ordinary requests. Older servers only read
            # request_id, so give them a stable, directory-scoped retry key.
            assert self._dir is not None
            wire_request_key = await asyncio.to_thread(fixed_request_key, self._dir, request_id)
            body["request_id"] = wire_request_key
            body["fixed_request_id"] = request_id
        if self._user_id:
            body["user_id"] = self._user_id
        if self._required_model:
            body["required_model"] = self._required_model
        if self._required_features:
            body["required_features"] = list(self._required_features)
        try:
            r = await self._http.post(
                f"{self._pool_url}/credentials/lease",
                headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-claude")},
                json=body,
            )
        except (httpx.ConnectError, httpx.ReadTimeout) as e:
            raise PoolConnectionError("ConnectError", str(e)) from e
        except httpx.HTTPError as e:
            raise PoolConnectionError("HTTPError", str(e)) from e

        if r.status_code in (401, 403):
            self._on_key_rejected(r.status_code)
            raise PoolAuthError(
                f"HTTP{r.status_code}", r.text[:500] or "authorization failed",
            )
        if r.status_code >= 400:
            detail = _detail_or_text(r)
            raise PoolUpstreamError(
                str(detail.get("code") or f"HTTP{r.status_code}"),
                str(detail.get("message") or r.text[:500]),
            )
        self._lease_rid.retire()
        data = r.json()
        # Rolling-upgrade compatibility: an older server (pre-schema-34) ignores
        # `fixed_request_id` and echoes back our hashed wire retry key in
        # `request_id`. Restore the caller's business request_id so
        # `PooledClient.request_id` keeps the caller's ID instead of the hash.
        if (
            wire_request_key is not None
            and isinstance(data, dict)
            and data.get("request_id") == wire_request_key
        ):
            data["request_id"] = request_id
        return data

    async def _delete_lease(
        self, lease_id: str, exc: BaseException | None,
        usage: dict | None = None,
    ) -> None:
        """`usage` only on the shared session's final release, never a swap's."""
        body: dict[str, Any] = error_fields(exc, (ClaudeSDKError,))
        wire = _usage.to_wire(usage)
        if wire is not None:
            body["usage"] = wire
        await release_lease(lambda: self._http.request(
            "DELETE",
            f"{self._pool_url}/credentials/lease/{lease_id}",
            headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-claude")},
            json=body,
        ), lease_id)

    # ============================================================ error reporting
    async def report_error(self, code: str, message: str) -> dict:
        """Mid-lease: tell the pool about a backend error (429 rate
        limit, quota exhausted, etc.) so it can mark the account COOLING
        and route parallel leases elsewhere. The lease itself stays
        alive — caller decides whether to keep using it or tear down
        and re-lease on a different account.
        """
        lease_id = await self._current_lease_id()
        if lease_id is None:
            return {}
        try:
            r = await self._http.post(
                f"{self._pool_url}/credentials/lease/{lease_id}/report-error",
                headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-claude")},
                json={"code": code, "message": message},
            )
        except Exception as e:  # noqa: BLE001
            log.warning("report_error HTTP failed: %s", e)
            return {}
        if r.status_code in (401, 403):
            self._on_key_rejected(r.status_code)
        if r.status_code >= 400:
            log.warning("report_error %s: %s", r.status_code, r.text[:200])
            return {}
        return r.json()

    async def _current_lease_id(self) -> str | None:
        """The lease id to act on right now. Prefers the shared meta over our
        cached `self._lease_id` so non-leader holders track leader swaps — EXCEPT
        while `_pending_cold_restart` is set, when our running subprocess is
        still bound to `self._lease_id` (Account A) and must not attribute its
        errors to the leader's replacement lease (Account B)."""
        if self._pending_cold_restart:
            return self._running_lease_id or self._lease_id
        if self._dir is not None:
            with contextlib.suppress(Exception):
                async with locked_meta(self._dir) as meta:
                    if meta.lease_id is not None:
                        return meta.lease_id
        return self._running_lease_id or self._lease_id

    # ============================================================ introspection
    @property
    def account(self) -> str | None:
        return self._lease_account

    @property
    def lease_id(self) -> str | None:
        return self._lease_id

    @property
    def request_id(self) -> str | None:
        return self._lease_request_id

    @property
    def lease_ended(self) -> bool:
        return self._lease_ended_error is not None

    @property
    def lease_ended_error(self) -> PoolLeaseEndedError | None:
        return self._lease_ended_error

    @property
    def swap_mode(self) -> str:
        return self._swap_mode

    @property
    def session_id(self) -> str | None:
        return self._last_session_id


def _patch_access_token(dir_: Path, new_access: str, new_expires_s: float) -> None:
    """Rewrite dir/.credentials.json in CLI schema, overwriting only
    accessToken + expiresAt. Other fields (refreshToken, scopes, ...)
    preserved. Atomic rename, 0600 perms."""
    p = dir_ / ".credentials.json"
    try:
        payload = json.loads(p.read_text()) if p.exists() else {}
    except (OSError, ValueError):
        payload = {}
    nested = payload.setdefault("claudeAiOauth", {})
    nested["accessToken"] = new_access
    nested["expiresAt"] = int(new_expires_s * 1000)
    fd, tmp_name = tempfile.mkstemp(dir=str(dir_), prefix=".credentials.json.")
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, p)


def _detail_or_text(r: httpx.Response) -> dict:
    try:
        body = r.json()
    except Exception:
        return {}
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("error")
        if isinstance(detail, dict):
            return detail
    return {}
