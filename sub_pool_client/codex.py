"""PooledCodexClient — lease a Codex account from the pool and run
Codex CLI locally with a pool-managed auth.json.

Symmetric to `PooledClient` for claude:
  - The pool owns the OAuth refresh_token chain. The leased auth.json
    contains a fresh access_token but its refresh_token field is
    blanked out, so the local Codex CLI cannot independently rotate
    the chain (and racing rotations across concurrent leases can't
    happen).
  - A background poll task asks the pool for a refreshed access_token
    before the current one expires, then atomically rewrites the
    shared $CODEX_HOME/auth.json so the CLI picks up the new token on
    its next read.
  - On a backend error (consumer-detected 429 / auth_expired from
    upstream OpenAI), the caller can call `report_error(code, msg)`
    so the pool cools the account and routes other leases elsewhere.
  - The final release reports the shared session's token usage: every
    holder's codex writes its rollouts into this one CODEX_HOME, so the
    last holder out reads them all back (`_usage.CodexRollouts`).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from sub_pool_client._client_id import client_headers
from sub_pool_client import _egress_proxy, _usage
from sub_pool_client._health_watcher import HealthWatcher
from sub_pool_client._shared import (
    shielded_cleanup,
    error_fields,
    without_pool_env,
    LeaseRequestId,
    check_pool_url,
    cleanup_dir,
    dir_key,
    jittered,
    locked_meta,
    next_refresh_sleep,
    release_lease,
    shared_dir,
    sweep_stale_dirs_once,
    write_codex_auth,
)
from sub_pool_client.errors import (
    PoolAuthError,
    PoolConnectionError,
    PoolError,
    PoolUpstreamError,
)

log = logging.getLogger(__name__)


class PooledCodexClient:
    """Context manager that exposes a leased Codex account through CODEX_HOME.

    The pool leases a sanitized Codex CLI auth.json (no refresh_token).
    Codex itself runs on the caller's machine; this client prepares an
    isolated CODEX_HOME, reference-counts shared local use, polls the
    pool for refreshed access_tokens, and releases the lease on exit.
    """

    def __init__(
        self,
        *,
        pool_url: str | None = None,
        api_key: str | None = None,
        user_id: str | None = None,
        request_id: str | None = None,
        required_model: str | None = None,
        required_features: list[str] | None = None,
        codex_bin: str = "codex",
        http_client: httpx.AsyncClient | None = None,
        health_interval_s: float = 30.0,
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
        self._codex_bin = codex_bin
        self._health_interval_s = health_interval_s
        self._owned_http = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=10.0)

        self._dir: Path | None = None
        self._lease_id: str | None = None
        self._lease_account: str | None = None
        self._lease_account_id: int | None = None
        self._lease_request_id: str | None = None
        self._token_expires_at: float = 0.0
        # Fallback start of the shared session for a meta.json written by an
        # older client, which has no `started_at`.
        self._entered_at: float = 0.0

        self._poll_task: asyncio.Task | None = None
        self._health_task: asyncio.Task | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._is_poll_leader: bool = False
        self._key_rejected = False
        self._egress_info: dict | None = None
        self._egress_proxy: _egress_proxy.LocalEgressProxy | None = None
        # Set by a health swap to interrupt the poll loop's (possibly very long,
        # Codex tokens run ~10 days) sleep so it reschedules against the NEW
        # account's token expiry.
        self._poll_wake = asyncio.Event()
        # Cooperative shutdown signal for background HTTP loops so exiting
        # never hard-cancels an in-flight `httpx` call on a caller-shared pool.
        self._stop_event = asyncio.Event()

    async def __aenter__(self) -> "PooledCodexClient":
        key = dir_key(
            pool_url=self._pool_url,
            api_key=self._api_key,
            provider="codex",
            user_id=self._user_id,
            required_model=self._required_model,
            required_features=self._required_features,
        )
        await sweep_stale_dirs_once()
        self._dir = shared_dir(key)
        self._entered_at = time.time()
        try:
            await self._join_or_acquire_lease()
        except BaseException:
            if self._owned_http:
                with contextlib.suppress(Exception):
                    await self._http.aclose()
            raise
        try:
            await self._sync_egress_proxy()
        except BaseException:
            await shielded_cleanup(self._leave_lease(None),
                                   self._http.aclose() if self._owned_http else None)
            raise
        if self._is_poll_leader:
            self._start_leader_tasks()
        # Every holder runs the heartbeat — cheap, and takes over
        # leadership if the current leader exits.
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
        await shielded_cleanup(
            self._egress_proxy.aclose() if self._egress_proxy is not None else None,
            self._leave_lease(exc),
            self._http.aclose() if self._owned_http else None,
        )
        self._egress_proxy = None

    @property
    def codex_home(self) -> Path:
        if self._dir is None:
            raise RuntimeError("PooledCodexClient is not entered")
        return self._dir

    @property
    def env(self) -> dict[str, str]:
        env = _egress_proxy.strip_nested_egress_proxy_env(without_pool_env(os.environ))
        env["CODEX_HOME"] = str(self.codex_home)
        # Avoid ambient API keys or custom base URLs bypassing the leased
        # auth.json or routing the leased token outside the egress proxy.
        for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CHATGPT_BASE_URL", "CODEX_API_KEY"):
            env.pop(k, None)
        if self._egress_proxy is not None:
            env.update(self._egress_proxy.env_overrides(
                env,
                sync_tz=_egress_proxy.should_sync_tz(os.environ),
                sync_locale=_egress_proxy.should_sync_locale(os.environ),
            ))
        return env

    @property
    def account(self) -> str | None:
        return self._lease_account

    @property
    def lease_id(self) -> str | None:
        return self._lease_id

    @property
    def request_id(self) -> str | None:
        return self._lease_request_id


    async def report_error(self, code: str, message: str) -> dict:
        """Mid-lease: tell the pool about a backend error (429, quota,
        auth rejection) so it cools the account and routes parallel
        leases elsewhere. The lease itself stays alive — caller decides
        whether to keep using it or tear down and re-lease.
        """
        lease_id = await self._current_lease_id()
        if lease_id is None:
            return {}
        try:
            r = await self._http.post(
                f"{self._pool_url}/credentials/lease/{lease_id}/report-error",
                headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-codex")},
                json={"code": code, "message": message},
            )
        except Exception as e:  # noqa: BLE001
            log.warning("codex report_error HTTP failed: %s", e)
            return {}
        if r.status_code in (401, 403):
            self._on_key_rejected(r.status_code)
        if r.status_code >= 400:
            log.warning("codex report_error %s: %s", r.status_code, r.text[:200])
            return {}
        return r.json()

    async def _current_lease_id(self) -> str | None:
        """The lease id to act on now — prefers shared meta over our cached
        self._lease_id so a non-leader holder acts on the leader's swapped lease
        rather than a released old one."""
        if self._dir is not None:
            with contextlib.suppress(Exception):
                async with locked_meta(self._dir) as meta:
                    if meta.lease_id is not None:
                        return meta.lease_id
        return self._lease_id

    async def exec(
        self,
        prompt: str,
        *extra_args: str,
        cwd: str | Path | None = None,
        model: str | None = None,
        json_output: bool = False,
    ) -> asyncio.subprocess.Process:
        """Spawn `codex exec` with this lease's CODEX_HOME.

        The returned process is already started; callers decide how to read
        stdout/stderr and wait.
        """
        cmd = [self._codex_bin]
        # Fail-closed mid-session guard: if the lease gained a required static
        # egress proxy after entry (or the sidecar wasn't started yet), spin it
        # up now before launching `codex exec` so traffic never leaks via host IP.
        if (
            (self._egress_proxy is None or self._egress_proxy.passthrough)
            and _egress_proxy.require_egress_or_raise(self._egress_info, env=os.environ)
        ):
            await self._sync_egress_proxy()
            if self._egress_proxy is None or self._egress_proxy.passthrough:
                raise _egress_proxy.EgressRequiredError(
                    "codex egress proxy is required for this lease but is not running"
                )
        if self._egress_proxy is not None and not self._egress_proxy.passthrough:
            effective_cwd = (
                Path(cwd) if cwd is not None
                else (_egress_proxy.extract_codex_cd_arg(extra_args) or Path.cwd())
            )
            cfg_files = (self._dir / "config.toml",) if self._dir is not None else ()
            conflicts = _egress_proxy.check_codex_egress_conflicts(
                extra_args,
                domains=self._egress_proxy.domains,
                cwd=effective_cwd,
                config_files=cfg_files,
            )
            if conflicts:
                raise _egress_proxy.EgressRequiredError(
                    "codex egress proxy conflict: " + "; ".join(conflicts)
                )
            cmd.extend(_egress_proxy.CODEX_EGRESS_CLI_FLAGS)
        cmd.append("exec")
        if model:
            cmd += ["--model", model]
        if cwd is not None:
            cmd += ["--cd", str(cwd)]
        if json_output:
            cmd.append("--json")
        cmd.extend(extra_args)
        cmd.append(prompt)
        return await asyncio.create_subprocess_exec(
            *cmd,
            env=self.env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def _join_or_acquire_lease(self) -> None:
        assert self._dir is not None
        my_pid = os.getpid()
        # Set once a lease exists server-side: any failure after that (missing
        # bundle, disk write, meta persist, cancellation) releases it rather
        # than leaking it to the TTL reaper.
        new_lease_id: str | None = None
        try:
            async with locked_meta(self._dir) as meta:
                if meta.lease_id and meta.holders:
                    # Active lease already present — reuse it. Read identity +
                    # expiry from meta (shared source of truth): a prior health
                    # swap may have advanced them, and we may be promoted later.
                    self._lease_id = meta.lease_id
                    self._lease_account = meta.account
                    self._lease_account_id = meta.account_id
                    self._token_expires_at = meta.token_expires_at
                    self._egress_info = meta.egress if isinstance(meta.egress, dict) else None
                    meta.holders.append(my_pid)
                    # locked_meta cleared dead-pid leaders, so poll_leader is
                    # either a live pid or None. Claim leadership right away
                    # if vacant; otherwise the heartbeat task will promote
                    # us if the current leader exits.
                    if meta.poll_leader is None:
                        meta.poll_leader = my_pid
                        self._is_poll_leader = True
                    return

                if meta.lease_id:
                    # Every holder of the previous lease died without
                    # releasing it (see client.py): release it now.
                    stale, meta.lease_id = meta.lease_id, None
                    with contextlib.suppress(Exception):
                        await self._delete_lease(stale, None)
                lease = await self._post_lease(
                    self._request_id_req or self._lease_rid.value,
                )
                new_lease_id = lease["lease_id"]
                creds = lease.get("credentials") or {}
                auth_json = creds.get("auth_json")
                if not isinstance(auth_json, dict):
                    raise PoolUpstreamError(
                        "MissingBundle",
                        "lease response did not include a Codex auth_json bundle",
                    )
                write_codex_auth(self._dir, auth_json)
                self._lease_id = new_lease_id
                self._lease_account = lease.get("account")
                self._lease_account_id = lease.get("pool_account_id")
                self._lease_request_id = lease.get("request_id")
                self._token_expires_at = float(lease.get("token_expires_at") or 0.0)
                self._egress_info = lease.get("egress") if isinstance(lease.get("egress"), dict) else None
                meta.lease_id = self._lease_id
                meta.account = self._lease_account
                meta.account_id = self._lease_account_id
                meta.token_expires_at = self._token_expires_at
                meta.egress = self._egress_info
                meta.holders = [my_pid]
                meta.poll_leader = my_pid
                # Dates the shared session: rollouts are only read from here on.
                meta.started_at = time.time()
                meta.usage = None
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
        since = 0.0
        async with locked_meta(self._dir) as meta:
            if meta.holders:
                try:
                    meta.holders.remove(my_pid)
                except ValueError:
                    pass
            # Guard on self._is_poll_leader so a departing NON-leader in the
            # same process (identical pid) can't clear the live leader's seat
            # and trigger a spurious double-leader.
            if meta.poll_leader == my_pid and self._is_poll_leader:
                meta.poll_leader = None
            if not meta.holders:
                lease_id_to_release = meta.lease_id
                since = meta.started_at or self._entered_at
                last_out = True

        if last_out and lease_id_to_release is not None:
            # Before cleanup_dir: the rollouts live in this CODEX_HOME, which
            # is the shared session's alone — so all of them are its usage.
            usage = await _usage.collect(_usage.CodexRollouts(
                self._dir, since, exclusive=True,
            ).total)
            await self._delete_lease(lease_id_to_release, exc, usage=usage)
            cleanup_dir(self._dir)

    async def _heartbeat_loop(self, interval_s: float = 30.0) -> None:
        """Every tick a non-leader holder (a) re-syncs its cached lease state
        from meta — so its `.account` / `report_error` / a future promotion
        track a leader's health swap instead of a released old lease — and
        (b) promotes itself if the poll leader is gone."""
        try:
            while True:
                await asyncio.sleep(jittered(interval_s))
                if self._is_poll_leader or self._dir is None:
                    continue
                my_pid = os.getpid()
                promoted = False
                need_egress_sync = False
                async with locked_meta(self._dir) as meta:
                    if meta.lease_id is not None:
                        lease_changed = meta.lease_id != self._lease_id
                        self._lease_id = meta.lease_id
                        self._lease_account = meta.account
                        self._lease_account_id = meta.account_id
                        self._token_expires_at = meta.token_expires_at
                        if isinstance(meta.egress, dict):
                            self._egress_info = meta.egress
                            if self._egress_proxy is not None:
                                self._egress_proxy.update_egress(meta.egress, close_tunnels=lease_changed)
                            else:
                                need_egress_sync = True
                        elif meta.egress is None and self._egress_proxy is not None:
                            self._egress_info = None
                            self._egress_proxy.set_passthrough(True, close_tunnels=lease_changed)
                    if meta.poll_leader is None and my_pid in (meta.holders or []):
                        meta.poll_leader = my_pid
                        promoted = True
                if need_egress_sync and self._egress_proxy is None:
                    try:
                        await self._sync_egress_proxy()
                    except _egress_proxy.EgressRequiredError as exc:
                        log.error("codex heartbeat: required egress proxy unavailable: %s", exc)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("codex heartbeat: failed to start egress proxy: %s", exc)
                if promoted:
                    self._is_poll_leader = True
                    self._start_leader_tasks()
                    log.info("codex heartbeat: promoted self to poll leader")
                    return
        except asyncio.CancelledError:
            return

    async def _poll_loop(self) -> None:
        """Periodically ask the pool for a refreshed sanitized auth.json
        and rewrite the shared one. Codex CLI re-reads auth.json on its
        next call, so the rotation is transparent.
        """
        try:
            while not self._stop_event.is_set():
                self._poll_wake.clear()
                if self._stop_event.is_set():
                    return
                # Wake ~10 min before expiry (min 60s), or a fixed cadence when
                # the lease has no usable expiry (codex api-key tokens have none)
                # — shared with the CLI + claude SDK so the three schedulers
                # can't drift (see next_refresh_sleep).
                sleep_s = next_refresh_sleep(self._token_expires_at, time.time())
                # Interruptible: a health swap sets _poll_wake so we reschedule
                # against the NEW account's token expiry instead of oversleeping
                # on the old one (Codex tokens can be days out).
                woke_early = True
                try:
                    await asyncio.wait_for(self._poll_wake.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    woke_early = False
                if self._stop_event.is_set():
                    return
                if woke_early:
                    continue

                if self._dir is None or self._lease_id is None:
                    return

                lease_id_before = self._lease_id
                try:
                    new = await self._post_poll_token()
                except PoolAuthError:
                    return  # key rejected; _on_key_rejected stopped maintenance
                except Exception as e:  # noqa: BLE001
                    # If a swap rotated us mid-poll, this is just the OLD lease's
                    # 410 — don't clobber the new expiry the swap already set.
                    if self._lease_id != lease_id_before:
                        continue
                    log.warning("codex lease token poll failed: %s", e)
                    self._token_expires_at = time.time() + 60.0
                    continue

                # A health-driven swap may have rotated us onto a different
                # lease/account while this poll was in flight — the fetched
                # auth.json belongs to the OLD lease; writing it onto the NEW
                # account's shared file would clobber the swap.
                if self._lease_id != lease_id_before:
                    continue

                creds = new.get("credentials") or {}
                new_auth = creds.get("auth_json")
                new_exp = float(new.get("token_expires_at") or 0.0)
                if not isinstance(new_auth, dict) or not new_exp:
                    # Field names only: the body carries auth_json's tokens.
                    log.warning("codex poll returned an incomplete response "
                                "(fields: %s)", sorted(new))
                    continue

                try:
                    write_codex_auth(self._dir, new_auth)
                except OSError as e:
                    log.warning("failed to update codex auth.json: %s", e)
                    continue

                self._token_expires_at = new_exp
                if isinstance(new.get("egress"), dict):
                    await self._update_egress_info(new["egress"])
                log.debug(
                    "rotated codex access_token for lease %s (exp=%s)",
                    self._lease_id, new_exp,
                )
        except asyncio.CancelledError:
            return

    async def _post_poll_token(self) -> dict:
        assert self._lease_id is not None
        r = await self._http.post(
            f"{self._pool_url}/credentials/lease/{self._lease_id}/token",
            headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-codex")},
        )
        if r.status_code in (401, 403):
            self._on_key_rejected(r.status_code)
            raise PoolAuthError(f"HTTP{r.status_code}", "authorization failed")
        if r.status_code >= 400:
            detail = _detail_or_text(r)
            raise PoolUpstreamError(
                str(detail.get("code") or f"HTTP{r.status_code}"),
                str(detail.get("message") or r.text[:500]),
            )
        return r.json()

    # ============================================================ health swap
    async def _health_loop(self) -> None:
        """Leader-only: watch the lease's account health and swap to a fresh
        account when the pool marks the current one unhealthy — quota COOLING
        or INVALID after a revoked / auth-expired credential. Reuses the same
        `HealthWatcher` the `sp-codex` CLI uses; the running `codex` subprocess
        re-reads `auth.json` on its next call, so the swap is transparent.
        Without it a PooledCodexClient handed a dead account would 401 for the
        rest of the session with no way to recover.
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
            headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-codex")},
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

    async def _sync_egress_proxy(self) -> None:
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
        if self._dir is not None:
            _egress_proxy.write_codex_egress_config(
                self._dir,
                isolate_shell_proxy=_egress_proxy.should_isolate_codex_shell_proxy(os.environ),
                ambient_proxy_env=os.environ,
            )
        if self._egress_proxy is not None:
            self._egress_proxy.update_egress(self._egress_info, close_tunnels=True)
            return
        proxy = _egress_proxy.LocalEgressProxy(self._egress_info, ambient_env=os.environ)
        await proxy.start()
        self._egress_proxy = proxy

    async def _update_egress_info(self, egress_data: dict, *, close_tunnels: bool = False) -> None:
        if not _egress_proxy.is_valid_egress_payload(egress_data):
            return
        self._egress_info = egress_data
        if self._egress_proxy is not None:
            self._egress_proxy.update_egress(egress_data, close_tunnels=close_tunnels)
        elif _egress_proxy.require_egress_or_raise(egress_data, env=os.environ):
            # Account was bound to a static egress proxy mid-session while this
            # client started unbound: spin up LocalEgressProxy + config.toml now
            # so subsequent `exec()` calls route through the ISP proxy.
            await self._sync_egress_proxy()
        if self._dir is not None:
            with contextlib.suppress(Exception):
                async with locked_meta(self._dir) as meta:
                    if meta.lease_id == self._lease_id:
                        meta.egress = egress_data

    async def _on_healthy(self, health: dict) -> None:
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

    async def _on_unhealthy(self, health: dict) -> None:
        await self._swap_account(
            reason=str(health.get("reason") or "unhealthy"),
            lease_gone=bool(health.get("lease_gone")),
        )

    async def _swap_account(self, *, reason: str, lease_gone: bool = False) -> None:
        """Lease a replacement Codex account and rewrite the shared auth.json
        in place so the running CLI picks it up on its next call. Only the poll
        leader runs this. Best-effort: no other healthy account (503) → keep the
        current lease and let the next health tick retry.
        """
        if self._dir is None or self._lease_id is None:
            return
        old_lease_id = self._lease_id
        old_account = self._lease_account
        old_account_id = self._lease_account_id
        # Only restrict to unbound accounts when this client has no local proxy
        # yet; if a proxy already exists (including passthrough), it can switch
        # back to proxied mode seamlessly and sibling holders spin up their own
        # proxy in `_heartbeat_loop` when `meta.egress` gains a required proxy.
        unbound_only = self._egress_proxy is None and not _egress_proxy.egress_disabled_by_env(os.environ)
        try:
            # Our own request_id, never the caller's: the pool dedupes by it and
            # would hand back the current (unhealthy) lease, making the swap a
            # silent no-op forever. It survives a failed attempt, so a POST that
            # timed out after the pool committed it is handed back next tick.
            lease = await self._post_lease(
                self._lease_rid.value,
                require_unbound_egress=unbound_only,
            )
        except PoolError as e:
            log.info("codex health swap deferred: new lease failed: %s", e)
            return

        creds = lease.get("credentials") or {}
        auth_json = creds.get("auth_json")
        new_lease_id = lease.get("lease_id")
        new_account = lease.get("account")
        new_account_id = lease.get("pool_account_id")
        if not isinstance(auth_json, dict) or not new_lease_id:
            log.warning("codex health swap: lease response missing auth_json; keeping current")
            await self._release_swap_dup(new_lease_id, old_lease_id)
            return
        new_egress = lease.get("egress") if isinstance(lease.get("egress"), dict) else None
        if unbound_only and _egress_proxy.is_valid_egress_payload(new_egress):
            log.info(
                "codex health swap deferred: replacement %s requires an egress proxy "
                "(re-enter PooledCodexClient to switch safely)",
                new_account,
            )
            await self._release_swap_dup(new_lease_id, old_lease_id)
            return
        # Same-account guard keys on the immutable server account_id, NOT the
        # name (a delete+recreate of the same name is a DIFFERENT account and
        # must swap in). For a cooled swap the same account means "nothing to
        # swap to" — keep the current lease. But when the lease is GONE
        # (lease_gone, 410/404), the same account on a NEW lease_id IS the
        # recovery; only a byte-identical lease_id is truly nothing gained.
        same_lease = new_lease_id == old_lease_id
        same_account = (
            same_lease
            or (new_account_id is not None and old_account_id is not None
                and new_account_id == old_account_id)
        )
        if same_lease or (same_account and not lease_gone):
            await self._release_swap_dup(new_lease_id, old_lease_id)
            log.info("codex health swap: no other account available (still on %s)",
                     old_account)
            return

        new_exp = float(lease.get("token_expires_at") or 0.0)
        # Commit under the meta lock so the poll loop's post-await lease_id
        # re-check sees the rotation and drops any stale token write. No await
        # between the disk write and the meta / self advance.
        #
        # `committed` marks ownership of the new lease — set BEFORE the block
        # exit persists meta.json. If that persist fails (ENOSPC), committed is
        # already True so the finally does NOT delete the new lease: self._
        # lease_id / auth.json already use it and deleting it would strand us on
        # a dead lease (health 410 → no self-heal). meta.json stays stale and
        # self-corrects next write; the old lease is reaped by TTL.
        committed = False
        try:
            async with locked_meta(self._dir) as meta:
                write_codex_auth(self._dir, auth_json)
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
                if self._egress_proxy is not None:
                    if _egress_proxy.is_valid_egress_payload(new_egress):
                        assert new_egress is not None
                        self._egress_proxy.update_egress(new_egress, close_tunnels=True)
                    else:
                        self._egress_proxy.set_passthrough(True, close_tunnels=True)
                self._poll_wake.set()
                committed = True
        finally:
            if not committed:
                await asyncio.shield(self._delete_lease(new_lease_id, None))

        # Release the cooled/dead old lease (skipped if the meta persist above
        # threw — it then falls to the reaper).
        await asyncio.shield(self._delete_lease(old_lease_id, None))
        log.info("codex health-swapped account %s → %s (lease %s → %s; reason: %s)",
                 old_account, new_account, old_lease_id, new_lease_id, reason[:80])

    async def _release_swap_dup(self, new_lease_id, old_lease_id) -> None:
        """Release a just-acquired lease we decided not to keep (missing
        auth_json or same-account) so a deferred swap never leaks it. Shielded
        so an __aexit__ cancel on the DELETE can't skip the cleanup."""
        if new_lease_id and new_lease_id != old_lease_id:
            await asyncio.shield(self._delete_lease(new_lease_id, None))

    async def _post_lease(
        self, request_id: str, *, require_unbound_egress: bool = False,
    ) -> dict:
        body: dict[str, Any] = {"provider": "codex", "request_id": request_id}
        if self._user_id:
            body["user_id"] = self._user_id
        if self._required_model:
            body["required_model"] = self._required_model
        if self._required_features:
            body["required_features"] = list(self._required_features)
        if require_unbound_egress:
            body["require_unbound_egress"] = True
        try:
            r = await self._http.post(
                f"{self._pool_url}/credentials/lease",
                headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-codex")},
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
        return r.json()

    async def _delete_lease(
        self, lease_id: str, exc: BaseException | None,
        usage: dict | None = None,
    ) -> None:
        """`usage` only on the shared session's final release, never a swap's."""
        body: dict[str, Any] = error_fields(exc, (PoolError,))
        wire = _usage.to_wire(usage)
        if wire is not None:
            body["usage"] = wire
        # Never raises into a swap / release path (the reaper is the backstop).
        await release_lease(lambda: self._http.request(
            "DELETE",
            f"{self._pool_url}/credentials/lease/{lease_id}",
            headers={"authorization": f"Bearer {self._api_key}", **client_headers("sdk-codex")},
            json=body,
        ), lease_id)


def _detail_or_text(r: httpx.Response) -> dict[str, Any]:
    try:
        d = r.json()
    except ValueError:
        return {"message": r.text}
    if isinstance(d, dict) and isinstance(d.get("detail"), dict):
        return d["detail"]
    if isinstance(d, dict):
        return d
    return {"message": str(d)}
