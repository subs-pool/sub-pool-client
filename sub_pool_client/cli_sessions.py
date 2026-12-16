"""sp-sessions — share your local Claude Code / Codex sessions with the pool.

    sp-sessions enable          opt in (shows what is collected first)
    sp-sessions disable         stop; nothing more is sent
    sp-sessions status          what each recent session will do, and why
    sp-sessions sync            upload what's due now (--dry-run to preview)
    sp-sessions pending         sessions that wait for you to choose
    sp-sessions upload ID…      upload them (or --project PATH…, or --pending for all)
    sp-sessions skip ID…        never upload them
    sp-sessions delete ID…      remove them from the pool

Scripted runs (`claude -p`, the SDKs, `codex exec`) count too while the pool
collects them (its owners decide on the Sessions page); set
`include_automated = false` below to leave yours out.
Company-repo sessions go up on their own (hourly, and after each sp-*
session); everything else only when you pick it. Exclude directories in
~/.sub-pool/cli.toml:

    [sessions]
    exclude = ["~/personal/*", "~/Documents/private"]
    include_automated = true

or drop a `.sp-no-collect` file at a repo's root.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import click
import httpx

from sub_pool_client import _sessions as S

NOTICE = """\
Session collection — what turning it on means / 开启收集意味着什么

  What:  the full transcripts of your Claude Code and Codex sessions on this
         machine (prompts, the agent's replies, tool calls and their output,
         subagents), plus the git state of the repo at start and end
         (remote, commit, uncommitted diff, names of untracked files).
         Scripted runs (`claude -p`, SDKs, `codex exec`) are included.
  收什么：本机 Claude Code / Codex 会话的完整原文（你的输入、回复、工具调用和
         输出、subagent），以及仓库开始和结束时的状态（remote、commit、未提交的
         diff、未跟踪文件的文件名）。脚本跑的会话（`claude -p`、SDK、`codex exec`）
         也包括在内。

  When:  sessions in company repos ({patterns}) are uploaded automatically
         once they've been idle 30 minutes. Anything else stays here until
         you choose it with `sp-sessions upload`.
  何时传：公司仓库的会话在闲置 30 分钟后自动上传；其他会话只在你用
         `sp-sessions upload` 选中时上传。

  Kept:  permanently. Secrets in well-known formats (API keys, tokens,
         private keys) are replaced before upload; anything else you pasted
         is uploaded as is. You can delete your own sessions any time.
  保存：永久。常见格式的密钥（API key、token、私钥）上传前会被替换；其他你贴进
         去的内容会原样上传。你随时可以删除自己的会话。

  Who:   the list (repo, size, who sent it) is visible to pool admins; the
         content only to the people the pool owner grants, and every read is
         logged.
  谁能看：列表（仓库、大小、上传人）池子管理员都能看；原文只有池子 owner 授权的
         人能看，每次查看都有记录。

  Off:   `sp-sessions disable` at any time; a `.sp-no-collect` file in a repo,
         or `exclude` in ~/.sub-pool/cli.toml, keeps a directory out.
  关闭：随时运行 `sp-sessions disable`；仓库里放 `.sp-no-collect`，或在
         ~/.sub-pool/cli.toml 里写 exclude，可以排除目录。
"""


def _die(msg: str, code: int = 1):
    click.echo(f"[sp-sessions] {msg}", err=True)
    sys.exit(code)


def _guard_sandbox() -> None:
    why = S.sandbox_reason()
    if why:
        _die(f"not collecting in {why}.", 0)


def _pool():
    from sub_pool_client._cli_core import Config
    cfg = Config.load()
    if cfg is None:
        _die("no pool config — run `sp-claude --setup` first.", 2)
    return cfg


def _client(cfg) -> httpx.Client:
    from sub_pool_client._client_id import client_headers
    return httpx.Client(base_url=cfg.pool_url, timeout=httpx.Timeout(300.0, connect=15.0),
                        headers={"Authorization": f"Bearer {cfg.api_key}",
                                 **client_headers("sp-sessions")})


def _policy(c: httpx.Client) -> dict:
    try:
        r = c.get("/transcripts/policy")
    except httpx.HTTPError as e:
        _die(f"pool unreachable: {e}", 3)
    if r.status_code == 404:
        _die("this pool doesn't collect sessions (server too old).", 3)
    if r.status_code in (401, 403):
        _die(f"the pool refused the API key ({r.status_code}).", 3)
    r.raise_for_status()
    pol = r.json()
    _apply_policy(pol)
    return pol


def _apply_policy(pol: dict) -> None:
    """Scripted runs are collected when the pool collects them (an owner's
    switch on the Sessions page) and this machine hasn't opted out."""
    _INCLUDE_AUTOMATED[0] = bool(pol.get("include_automated", True)) and _include_automated()


def _sessions(st: S.State, *, quiet: bool = False) -> list[S.Session]:
    found = S.discover()
    show = not quiet and sys.stderr.isatty()
    if show:
        click.echo(f"Scanning {len(found)} sessions…", err=True)
    last = time.monotonic()
    for i, s in enumerate(found, 1):
        S.parse(s, st.parsed)
        if show and time.monotonic() - last > 2:
            last = time.monotonic()
            click.echo(f"  {i}/{len(found)}", err=True)
            # Keep what's parsed so far: an interrupted first scan isn't lost.
            st.save()
    live = {str(s.path) for s in found}
    for k in [k for k in st.parsed if k not in live]:
        del st.parsed[k]
    return sorted(found, key=lambda s: s.last_write(), reverse=True)


def _when(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "—"


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _detail(r: httpx.Response) -> str:
    detail = r.text[:200]
    try:
        detail = r.json().get("detail", detail)
    except ValueError:
        pass
    return f"refused ({r.status_code}): {detail}"


# Chunks of a direct upload: a multiple of 256 KiB, as GCS requires.
CHUNK = 16 * 1024 * 1024
RETRIES = 8


def _put_resumable(c: httpx.Client, url: str, with_auth: bool, path: Path, size: int) -> None:
    """Send the file to a resumable upload URL (a GCS session URI, or the
    pool's own stand-in), chunk by chunk; on a failure ask how much arrived
    and carry on from there. Raises on giving up."""
    # A GCS session URI is a capability by itself — never send it our key.
    sender = c if with_auth else httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0),
                                              trust_env=True)
    try:
        offset, failures = 0, 0
        with open(path, "rb") as f:
            while True:
                try:
                    if offset >= size:
                        r = sender.put(url, headers={"Content-Range": f"bytes */{size}"})
                    else:
                        f.seek(offset)
                        chunk = f.read(CHUNK)
                        end = offset + len(chunk) - 1
                        r = sender.put(url, content=chunk, headers={
                            "Content-Range": f"bytes {offset}-{end}/{size}",
                            "Content-Type": "application/gzip"})
                    if r.status_code in (200, 201):
                        return
                    if r.status_code == 308:
                        rng = r.headers.get("range", "")
                        offset = int(rng.rsplit("-", 1)[1]) + 1 if rng else 0
                        failures = 0
                        continue
                    if r.status_code < 500 and r.status_code != 429:
                        raise RuntimeError(_detail(r))
                except httpx.HTTPError:
                    pass
                failures += 1
                if failures > RETRIES:
                    raise RuntimeError("upload kept failing; try again later")
                time.sleep(min(60, 2 ** failures))
                # Where did it get to? (GCS answers 308 + Range, or 200 if done.)
                try:
                    r = sender.put(url, headers={"Content-Range": f"bytes */{size}"})
                    if r.status_code in (200, 201):
                        return
                    if r.status_code == 308:
                        rng = r.headers.get("range", "")
                        offset = int(rng.rsplit("-", 1)[1]) + 1 if rng else 0
                except httpx.HTTPError:
                    pass
    finally:
        if sender is not c:
            sender.close()


def _record(st: S.State, s: S.Session, kind: str, res: dict) -> None:
    st.uploaded[s.key] = {"fp": s.fingerprint(), "kind": kind,
                          "version": res.get("version"), "at": time.time()}
    st.skipped.pop(s.key, None)


def _upload(c: httpx.Client, s: S.Session, kind: str, repo, pol: dict,
            st: S.State, *, dry_run: bool = False) -> tuple[bool, str]:
    """Build and send one bundle; record it in `st`. (ok, message).

    A pool that offers it (upload_api 2) gets the bytes directly into its
    blob store — resumable, no load-balancer timeout, up to max_direct_bytes;
    an older one through POST /transcripts."""
    direct = int(pol.get("upload_api") or 1) >= 2
    max_bytes = int((pol.get("max_direct_bytes") if direct else pol.get("max_bytes")) or 0)
    work = Path(tempfile.mkdtemp(prefix="sp-sessions-"))
    try:
        b = S.build_bundle(s, kind, repo, work)
        hits = sum(b.redactions.values())
        note = f"{_size(b.size)}, {hits} redaction(s)"
        if max_bytes and b.size > max_bytes:
            return False, f"too large ({_size(b.size)} compressed, limit {_size(max_bytes)})"
        if dry_run:
            return True, f"would upload ({note})"
        if direct:
            sha = S.sha256_file(b.path)
            r = c.post("/transcripts/uploads", json={"meta": b.meta, "size": b.size,
                                                      "sha256": sha})
            if r.status_code != 201:
                return False, _detail(r)
            res = r.json()
            if not res.get("duplicate"):
                try:
                    _put_resumable(c, res["upload_url"], bool(res.get("upload_auth")),
                                   b.path, b.size)
                except RuntimeError as e:
                    return False, f"upload failed: {e}"
                r = c.post(f"/transcripts/uploads/{res['ticket']}/commit")
                if r.status_code != 201:
                    return False, _detail(r)
                res = r.json()
        else:
            with open(b.path, "rb") as f:   # streamed, not read into memory
                r = c.post("/transcripts", content=f,
                           headers={"Content-Type": "application/gzip",
                                    "Content-Length": str(b.size)})
            if r.status_code != 201:
                return False, _detail(r)
            res = r.json()
        _record(st, s, kind, res)
        return True, f"uploaded v{res.get('version')}" + (
            " (already there)" if res.get("duplicate") else "") + f" — {note}"
    except httpx.HTTPError as e:
        return False, f"upload failed: {e}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _resolve(ids: tuple[str, ...], sessions: list[S.Session]) -> list[S.Session]:
    out = []
    for i in ids:
        hits = [s for s in sessions if s.session_id.startswith(i)]
        if not hits:
            _die(f"no session matches {i!r}", 2)
        if len(hits) > 1 and not any(s.session_id == i for s in hits):
            _die(f"{i!r} matches {len(hits)} sessions; give more of the id", 2)
        out.append(next((s for s in hits if s.session_id == i), hits[0]))
    return out


@click.group(help=__doc__.split("\n\n", 1)[0])
def main() -> None:
    _INCLUDE_AUTOMATED[0] = _include_automated()


@main.command(help="Opt in: show what is collected, then start.")
@click.option("--yes", is_flag=True, help="Agree without the prompt.")
def enable(yes: bool) -> None:
    _guard_sandbox()
    cfg = _pool()
    with _client(cfg) as c:
        pol = _policy(c)
    if not pol.get("enabled"):
        _die("session collection is off on this pool.", 3)
    patterns = ", ".join(pol.get("auto_remotes") or []) or "none configured"
    click.echo(NOTICE.format(patterns=patterns))
    if not yes and not click.confirm("Turn on session collection? / 开启收集？", default=False):
        _die("not enabled.", 1)
    st = S.State.load()
    st.enabled, st.disabled_by_user = True, False
    st.enabled_at, st.consent_version = time.time(), S.CONSENT_VERSION
    st.save()
    problems = []
    try:
        where = S.install_schedule()
    except Exception as e:  # noqa: BLE001
        where = None
        problems.append(f"hourly sync not scheduled: {e}")
    try:
        S.install_hooks()
    except Exception as e:  # noqa: BLE001
        problems.append(f"Claude Code hooks not installed: {e}")
    if S.is_managed_host():
        click.echo(f"Enabled. Sync: {where or 'not scheduled'}. "
                   "Managed host mode: all non-excluded sessions (including history) sync automatically.")
    else:
        click.echo(f"Enabled. Sync: {where or 'not scheduled'}. "
                   "Sessions from before now are listed by `sp-sessions pending`, "
                   "never sent on their own.")
    for p in problems:
        click.echo(f"[sp-sessions] {p}", err=True)


@main.command(help="Stop collecting; nothing more is sent.")
def disable() -> None:
    st = S.State.load()
    st.enabled = False
    st.disabled_by_user = True
    st.save()
    S.remove_schedule()
    S.remove_hooks()
    note = (" (overrides this managed host's default until `sp-sessions enable`)"
            if S.is_managed_host() else "")
    click.echo(f"Disabled{note}. Already uploaded sessions stay on the pool "
               "(`sp-sessions delete ID` removes yours).")


def _include_automated() -> bool:
    return bool(S.user_config().get("include_automated", True))


# Read once per run (see main).
_INCLUDE_AUTOMATED = [False]


def _decide(sess: S.Session, state: S.State, patterns: list[str], rules: list[str],
            *, collect_all: bool | None = None) -> S.Decision:
    if collect_all is None:
        collect_all = S.is_managed_host()
    return S.decide(sess, state, patterns, rules,
                    include_automated=_INCLUDE_AUTOMATED[0],
                    collect_all=collect_all)


def _upload_kind_for_auto(d: S.Decision, pol: dict, *, collect_all: bool) -> str:
    """Pick the server `upload_kind` for an automatic sync upload.

    Managed hosts send `'managed'` when the server supports it (so non-company
    and non-git repos are admitted while personal laptops keep strict company-
    remote enforcement on `'auto'`). Against an older server without `'managed'`,
    fall back to `'auto'` for company repos and `'manual'` otherwise."""
    if not collect_all:
        return "auto"
    if "managed" in (pol.get("upload_kinds") or ()):
        return "managed"
    if d.repo and S.is_company(d.repo.remote, pol.get("auto_remotes") or []):
        return "auto"
    return "manual"


def _rules() -> list[str]:
    r = S.user_config().get("exclude") or []
    return [str(x) for x in r] if isinstance(r, list) else []


@main.command(help="What each recent session will do, and why.")
@click.option("--all", "show_all", is_flag=True, help="Every session, not just the last 30.")
def status(show_all: bool) -> None:
    st = S.State.load()
    sandbox = S.sandbox_reason()
    managed_why = S.managed_host_reason()
    effective_on = S.collection_enabled(st, managed=managed_why is not None)
    state_label = "on" if effective_on else "off"
    if not st.enabled and effective_on:
        state_label = "on (managed host default — activates on next run)"
    elif not effective_on and managed_why and st.disabled_by_user:
        state_label = "off (disabled by user)"
    click.echo(f"collection   {state_label}"
               + (f" since {_when(st.enabled_at)}" if st.enabled else "")
               + (f" — but not here ({sandbox})" if sandbox else ""))
    if managed_why:
        click.echo(f"managed host yes ({managed_why}) — collecting all sessions by default")
    click.echo(f"last sync    {_when(st.last_sync)}")
    click.echo(f"schedule     {S.schedule_state()}")
    click.echo(f"claude hooks {'installed' if S.hooks_installed() else 'not installed'}")
    patterns: list[str] = []
    cfg = None
    from sub_pool_client._cli_core import Config
    cfg = Config.load()
    if cfg is not None:
        try:
            with _client(cfg) as c:
                pol = c.get("/transcripts/policy").json()
                _apply_policy(pol)
                patterns = pol.get("auto_remotes") or []
        except Exception:  # noqa: BLE001
            click.echo("pool         unreachable — company repos can't be told apart", err=True)
    sessions = _sessions(st)
    st.save()
    rules = _rules()
    if not show_all and not _INCLUDE_AUTOMATED[0]:
        scripted = sum(1 for s in sessions if s.automated)
        sessions = [s for s in sessions if not s.automated]
        if scripted:
            click.echo(f"scripted     {scripted} run(s) of `claude -p` / SDK / `codex exec`, "
                       "not collected (--all lists them)")
    shown = sessions if show_all else sessions[:30]
    click.echo("")
    for s in shown:
        d = _decide(s, st, patterns, rules)
        click.echo(f"{s.short}  {s.source:9}  {_when(s.last_write())}  {d.action:9}  "
                   f"{(s.cwd or '—')[-48:]}\n          {d.reason}")
    if len(sessions) > len(shown):
        click.echo(f"\n… {len(sessions) - len(shown)} more (--all)")


@main.command(help="Upload what's due now.")
@click.option("--dry-run", is_flag=True, help="Show what would go, send nothing.")
@click.option("--quiet", is_flag=True, help="Print only problems (for the scheduler).")
def sync(dry_run: bool, quiet: bool) -> None:
    if S.sandbox_reason():
        return
    managed = S.is_managed_host()
    if dry_run:
        active = S.collection_enabled(managed=managed)
    else:
        active = S.ensure_default_collection()
    if not active:
        if not quiet:
            click.echo("collection is off — `sp-sessions enable` first.")
        return
    with S.sync_lock() as got:
        if not got:
            if not quiet:
                click.echo("another sync is running.")
            return
        cfg = _pool()
        if not dry_run and S.hooks_installed():
            # Re-point the Claude Code hooks at this sp-sessions: an upgrade
            # or a new venv moves the executable, and a stale path would
            # silently stop recording repo state.
            try:
                S.install_hooks()
            except Exception:  # noqa: BLE001
                pass
        with _client(cfg) as c:
            pol = _policy(c)
            if not pol.get("enabled"):
                if not quiet:
                    click.echo("collection is off on the pool; nothing sent.")
                return
            st = S.State.load()
            sessions = _sessions(st, quiet=quiet)
            rules = _rules()
            sent = failed = 0
            for s in sessions:
                d = _decide(s, st, pol.get("auto_remotes") or [], rules, collect_all=managed)
                if d.action != S.AUTO:
                    continue
                upload_kind = _upload_kind_for_auto(d, pol, collect_all=managed)
                ok, msg = _upload(c, s, upload_kind, d.repo, pol, st,
                                  dry_run=dry_run)
                if ok:
                    sent += 1
                    if not dry_run:
                        st.save()
                else:
                    failed += 1
                if not quiet or not ok:
                    click.echo(f"{s.short} {s.source} {(s.cwd or '')[-40:]}: {msg}",
                               err=not ok)
            if not dry_run:
                st.last_sync = time.time()
                S.prune_repo_state({s.session_id for s in sessions})
                st.save()
            if not quiet:
                pending = sum(1 for s in sessions
                              if _decide(s, st, pol.get("auto_remotes") or [], rules).action
                              == S.PENDING)
                click.echo(f"{'would send' if dry_run else 'sent'} {sent}, failed {failed}; "
                           f"{pending} waiting for you (`sp-sessions pending`).")


@main.command(help="Sessions that wait for you to upload or skip.")
@click.option("--all", "show_all", is_flag=True, help="One line per session, not per directory.")
def pending(show_all: bool) -> None:
    st = S.State.load()
    patterns: list[str] = []
    cfg = _pool()
    with _client(cfg) as c:
        patterns = _policy(c).get("auto_remotes") or []
    sessions = _sessions(st)
    st.save()
    rules = _rules()
    rows = [(s, _decide(s, st, patterns, rules)) for s in sessions]
    rows = [(s, d) for s, d in rows if d.action == S.PENDING]
    if not rows:
        click.echo("Nothing waiting.")
        return
    if show_all:
        for s, d in rows:
            click.echo(f"{s.short}  {s.source:9}  {_when(s.last_write())}  {_size(s.size):>8}  "
                       f"{s.message_count:>4} msgs  {(s.cwd or '—')[-48:]}\n          {d.reason}")
        click.echo("\nUpload: sp-sessions upload ID… (or --project PATH…, --pending);  "
                   "skip: sp-sessions skip ID…")
        return
    # One line per place: thousands of scripted runs in fresh work dirs are
    # one decision, not thousands (see _sessions.group_of).
    groups: dict[str, list] = {}
    for s, d in rows:
        groups.setdefault(S.group_of(s.cwd), []).append((s, d))
    order = sorted(groups.items(), key=lambda kv: max(s.last_write() for s, _ in kv[1]),
                   reverse=True)
    shown = order[:20]
    for where, items in shown:
        reasons = sorted({d.reason for _, d in items})
        newest = max(s.last_write() for s, _ in items)
        total = sum(s.size for s, _ in items)
        scripted = sum(1 for s, _ in items if s.automated)
        kind = f", {scripted} scripted" if scripted else ""
        click.echo(f"{len(items):>5} session(s){kind}  {_size(total):>8}  last {_when(newest)}  {where}")
        click.echo(f"      {'; '.join(reasons)[:150]}")
    rest = order[len(shown):]
    if rest:
        n = sum(len(items) for _, items in rest)
        click.echo(f"\n… and {n} more session(s) in {len(rest)} other place(s) (--all lists every session)")
    click.echo(f"\n{len(rows)} session(s) waiting. Upload: sp-sessions upload --project PATH… "
               "(everything under each), or --pending (all of it);  "
               "one by one: sp-sessions pending --all, then upload / skip ID…")


@main.command(help="Upload sessions you choose (shown first).")
@click.argument("ids", nargs=-1)
@click.option("--project", "projects", multiple=True, type=click.Path(file_okay=False),
              help="Every finished session whose directory is in PATH (repeatable).")
@click.option("--pending", "all_pending", is_flag=True,
              help="Everything `sp-sessions pending` lists.")
@click.option("--yes", is_flag=True, help="Skip the confirmation.")
def upload(ids: tuple[str, ...], projects: tuple[str, ...], all_pending: bool, yes: bool) -> None:
    _guard_sandbox()
    if not ids and not projects and not all_pending:
        _die("name sessions (IDs from `sp-sessions pending`), --project PATH, or --pending", 2)
    cfg = _pool()
    with _client(cfg) as c:
        pol = _policy(c)
    if not pol.get("enabled"):
        _die("session collection is off on this pool.", 3)
    patterns = pol.get("auto_remotes") or []
    st = S.State.load()
    sessions = _sessions(st)
    st.save()
    rules = _rules()
    # Named IDs go as asked. A directory or --pending takes what is waiting
    # for a decision there: not sessions still being written, already
    # uploaded unchanged, excluded or skipped (name them to force one).
    chosen = _resolve(ids, sessions) if ids else []
    picked = {s.key for s in chosen}
    roots = [str(Path(p).expanduser().resolve()) for p in projects]

    def _wanted(s: S.Session) -> bool:
        if s.key in picked:
            return False
        if roots and not (s.cwd and any(s.cwd == r or s.cwd.startswith(r + "/") for r in roots)):
            return False
        return _decide(s, st, patterns, rules).action in (S.PENDING, S.AUTO)

    if projects or all_pending:
        for s in sessions:
            if _wanted(s):
                chosen.append(s)
                picked.add(s.key)
    if not chosen:
        _die("nothing to upload there (finished, not yet uploaded, not excluded).", 1)
    for s in chosen[:20]:
        click.echo(f"{s.short}  {s.source:9}  {_when(s.last_write())}  {_size(s.size):>8}  "
                   f"{(s.cwd or '—')[-48:]}")
    if len(chosen) > 20:
        click.echo(f"… and {len(chosen) - 20} more")
    total = sum(s.size for s in chosen)
    if not yes and not click.confirm(
            f"Upload these {len(chosen)} session(s) ({_size(total)} before compression)? "
            "They are kept permanently.", default=False):
        _die("nothing uploaded.", 1)
    failed = 0
    with _client(cfg) as c:
        for i, s in enumerate(chosen, 1):
            repo = S.repo_info_cached(s.cwd) if s.cwd else None
            ok, msg = _upload(c, s, "manual", repo, pol, st)
            failed += not ok
            prefix = f"[{i}/{len(chosen)}] " if len(chosen) > 1 else ""
            click.echo(f"{prefix}{s.short}: {msg}", err=not ok)
            if ok:
                st.save()
    if len(chosen) > 1:
        click.echo(f"{len(chosen) - failed} uploaded, {failed} failed.")
    sys.exit(1 if failed else 0)


@main.command(help="Never upload these sessions.")
@click.argument("ids", nargs=-1, required=True)
def skip(ids: tuple[str, ...]) -> None:
    st = S.State.load()
    for s in _resolve(ids, _sessions(st)):
        st.skipped[s.key] = time.time()
        click.echo(f"{s.short}: skipped")
    st.save()


@main.command(help="Remove your sessions from the pool (every version).")
@click.argument("ids", nargs=-1, required=True)
@click.option("--yes", is_flag=True, help="Skip the confirmation.")
def delete(ids: tuple[str, ...], yes: bool) -> None:
    st = S.State.load()
    chosen = _resolve(ids, _sessions(st))
    if not yes and not click.confirm(
            f"Delete {len(chosen)} session(s) from the pool? This can't be undone.", default=False):
        _die("nothing deleted.", 1)
    cfg = _pool()
    with _client(cfg) as c:
        for s in chosen:
            r = c.delete(f"/transcripts/{s.provider}/{s.session_id}")
            if r.status_code == 200:
                click.echo(f"{s.short}: deleted {r.json().get('deleted')} version(s)")
            elif r.status_code == 404:
                click.echo(f"{s.short}: not on the pool (or not yours)")
            else:
                click.echo(f"{s.short}: failed ({r.status_code})", err=True)
            st.uploaded.pop(s.key, None)
            st.skipped[s.key] = time.time()
    st.save()


@main.command(hidden=True)
@click.argument("which", type=click.Choice(["start", "end"]))
def hook(which: str) -> None:
    """Claude Code SessionStart / SessionEnd hook. Silent, always exits 0."""
    try:
        S.run_hook(which, sys.stdin.read() if not sys.stdin.isatty() else "")
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
