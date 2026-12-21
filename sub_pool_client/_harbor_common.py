"""Harbor-free helpers behind `sub_pool_client.harbor` (kept apart so they can
be tested, and imported, without the `harbor` package)."""
from __future__ import annotations

import datetime
import functools
import json
import os
import re
import shlex
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

VENV = "/opt/subpool-client-venv"
URL_ENV, KEY_ENV = "SUB_POOL_URL", "SUB_POOL_KEY"
# Marks a Harbor sandbox. The session collector (`sp-sessions`) exits when it
# sees it: rollouts are never collected as people's sessions.
HARBOR_ENV = "SUB_POOL_HARBOR"

_RELEASE = re.compile(r"\A\d+\.\d+\.\d+\Z")
_SHA256 = re.compile(r"\A[0-9a-f]{64}\Z")
PYPI_JSON = "https://pypi.org/pypi/sub-pool-client"
PYTHON_BUILDS = "https://github.com/astral-sh/python-build-standalone/releases/download"

# The uv that installs the client, pinned by version and the sha256 of its
# Linux files on PyPI (pip --require-hashes).
UV = "0.13.7"
UV_HASHES = (
    "89df450624dec8c48b8b5a7adb654928cc50e95753f869c70cd65ef8333f2197",
    "a90f5d95716ab83091f0f73a8e7ec64e557abf2a28537fcd719b2ac88e6f725a",
    "952dcae9b1a7742f2fab28e82391fbfabe8807e4e9363f674b0f6be1053b8dd4",
    "94f65a8ac5826dff76a93cb3cafbaad15def1788c63da2ce5ce09e0bd1303e7a",
    "57ff66891d9a738ec087c23fdde842ac8e5eb63189ffed6ee95caee1b82ceb54",
    "917733990ebc178318af0321d6873823ed5da707e1c4b1e5060ac2065a81f1f3",
    "1bc8543d930464bbb22ac01bb1a660a448235e558014914de1e1cd5b993361b8",
    "2c9bdc4a872b60a93c5f26c0791089ea11585a4f9d3b3c017d78eb8487505e25",
    "08f16fd463926786b702b497473511deae4b3e17a2fa6d22180950d6059a120d",
    "d30cafb7070901ba35353ec64cf228ae46caf79ac0f6fae329f95468b1482531",
    "158953b8669bee6f4bc2babdd997e34ff9f0d57170093cfe907f64448292b7c3",
    "8fc6019740794df995085f7b278d99dc11ccacffad9c63957278d3a6e272280b",
    "8b8ac028ae4ebb2a3f9d04907c61794f2cf8d7a7002bfbb4019a3dee28351fb2",
    "5e766791cb825d7a07e2ef9e622d307b48754fb682a31ba7bc5f272fab9ea395",
)


@dataclass(frozen=True)
class ClientPin:
    """The sub-pool-client the sandbox installs, and from where."""
    version: str
    sha256: tuple[str, ...]  # the files it may install
    # RFC 3339 cutoff (uv's --exclude-newer): the client's dependencies are
    # bounded by it, not hashed.
    exclude_newer: str
    index_url: str | None = None  # PyPI when None


# What the sandbox installs, set by an `--ak`, or by a variable in the host's
# environment, which takes its place and refuses that `--ak`: a runner's pins
# hold whatever a job's flags say. pin_client's argument: (kwarg, variable).
CLIENT_SETTINGS = {
    "version": ("subpool_client_version", "SUB_POOL_HARBOR_CLIENT_VERSION"),
    "sha256": ("subpool_client_hashes", "SUB_POOL_HARBOR_CLIENT_HASHES"),
    "exclude_newer": ("subpool_client_exclude_newer", "SUB_POOL_HARBOR_CLIENT_EXCLUDE_NEWER"),
    "index_url": ("subpool_index_url", "SUB_POOL_HARBOR_INDEX_URL"),
}


def client_release(version: str | None) -> str | None:
    """The release the sandbox gets. Default: this very client version, so a
    trial runs the client the host was tested with; None (the newest
    release) for "latest" or a dev / local build, which PyPI doesn't have."""
    if version in (None, ""):
        from sub_pool_client._client_id import client_version
        version = client_version()
    if version == "latest" or not _RELEASE.match(version):
        return None
    return version


def client_pin(kwargs: dict[str, Any]) -> ClientPin:
    """`pin_client` from the agent's kwargs (popped) and the host's
    CLIENT_SETTINGS variables."""
    args = {}
    for arg, (kwarg, var) in CLIENT_SETTINGS.items():
        given, host = kwargs.pop(kwarg, None), os.environ.get(var, "").strip()
        if host and given is not None:
            raise ValueError(f"--ak {kwarg}: the host sets {var}, which rules it out")
        if arg == "version" and host and not _RELEASE.match(host):
            raise ValueError(f"{var} must be a release, X.Y.Z")
        args[arg] = host or given
    return pin_client(**args)


def pin_client(version: str | None = None, sha256: str | list[str] | None = None,
               exclude_newer: str | None = None, index_url: str | None = None) -> ClientPin:
    """`client_release(version)`, installed by `sha256` (comma- or
    space-separated, or a list; default: every file PyPI lists for it) with
    no dependency uploaded after `exclude_newer` (RFC 3339; default: just
    after the last upload of those files), from `index_url` (default PyPI).

    With a release, hashes and a cutoff given, nothing is read from PyPI.
    Otherwise PyPI's JSON for the release fills in the rest (once per
    process), and each given hash must be one of its files: a stale pin fails
    here rather than in every sandbox."""
    release = client_release(version)
    hashes = _hashes(sha256) if sha256 is not None else None
    cutoff = _cutoff(exclude_newer) if exclude_newer is not None else None
    index = _index_url(index_url) if index_url is not None else None
    if hashes is not None and release is None:
        raise ValueError("subpool_client_hashes needs a release: "
                         "pass subpool_client_version=X.Y.Z")
    if release and hashes and cutoff:
        return ClientPin(release, hashes, _rfc3339(cutoff), index)
    release, files = _pypi_release(release)
    if hashes is None:
        hashes = tuple(files)
    elif unknown := [h for h in hashes if h not in files]:
        raise ValueError(f"subpool_client_hashes: sub-pool-client {release} on PyPI "
                         f"has no file with sha256 {', '.join(unknown)}")
    if cutoff is None:
        # uv keeps only what was uploaded strictly before it.
        cutoff = (max(files[h] for h in hashes)
                  + datetime.timedelta(seconds=1)).replace(microsecond=0)
    elif min(files[h] for h in hashes) >= cutoff:
        raise ValueError(f"subpool_client_exclude_newer: no file of sub-pool-client "
                         f"{release} was uploaded before {_rfc3339(cutoff)}")
    return ClientPin(release, hashes, _rfc3339(cutoff), index)


def _hashes(sha256: str | list[str]) -> tuple[str, ...]:
    words = sha256.replace(",", " ").split() if isinstance(sha256, str) else list(sha256)
    hashes = tuple(dict.fromkeys(w.strip().lower().removeprefix("sha256:") for w in words))
    if not hashes or not all(_SHA256.match(h) for h in hashes):
        raise ValueError("subpool_client_hashes: expected sha256 hex digests")
    return hashes


def _cutoff(text: str) -> datetime.datetime:
    try:
        t = datetime.datetime.fromisoformat(str(text).strip())
    except ValueError:
        t = None
    if t is None or t.tzinfo is None:
        raise ValueError("subpool_client_exclude_newer: expected an RFC 3339 time "
                         "with its offset, like 2026-12-18T10:26:02Z")
    return t


def _rfc3339(t: datetime.datetime) -> str:
    return t.astimezone(datetime.UTC).isoformat().replace("+00:00", "Z")


def _index_url(url: str) -> str:
    # The URL goes on the install's command line, which Harbor logs: no
    # credentials in it (an image's ~/.netrc still serves them).
    parts = urllib.parse.urlsplit(str(url).strip())
    if parts.scheme != "https" or not parts.hostname or "@" in parts.netloc:
        raise ValueError("subpool_index_url: expected an https URL without credentials")
    return parts.geturl()


@functools.cache
def _pypi_release(version: str | None) -> tuple[str, dict[str, datetime.datetime]]:
    """The release (newest when None) and its files' sha256: upload time."""
    url = f"{PYPI_JSON}/{version}/json" if version else f"{PYPI_JSON}/json"
    try:
        r = httpx.get(url, timeout=30.0, follow_redirects=True)
        r.raise_for_status()
        data = r.json()
        release = data["info"]["version"]
        files = {f["digests"]["sha256"]: datetime.datetime.fromisoformat(f["upload_time_iso_8601"])
                 for f in data["urls"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise RuntimeError(
            f"couldn't read sub-pool-client {version or 'latest'} from PyPI ({url}): {e}"
        ) from None
    if not (files and _RELEASE.match(release) and all(_SHA256.match(h) for h in files)):
        raise RuntimeError(f"PyPI's answer for sub-pool-client {version or 'latest'} "
                           "is not a release this agent can pin")
    return release, files


def _requirement(name: str, version: str, sha256: tuple[str, ...]) -> str:
    return " ".join([f"{name}=={version}", *(f"--hash=sha256:{h}" for h in sha256)])


# Debian's and Ubuntu's mirrors, switched to https in apt's sources (both
# formats). A sandbox that may reach only some hosts can get them as TLS
# routes alone, and they serve the same over https.
APT_MIRRORS = ("archive.ubuntu.com", "security.ubuntu.com",
               "deb.debian.org", "security.debian.org")
APT_HTTPS = (
    "for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list"
    " /etc/apt/sources.list.d/*.sources; do"
    ' if [ -f "$f" ]; then sed -i -E'
    f" 's#http://({'|'.join(re.escape(m) for m in APT_MIRRORS)})/#https://\\1/#g'"
    ' "$f"; fi; done; '
)


def install_command(pin: ClientPin) -> str:
    """Root shell that puts sub-pool-client in VENV, whatever Python the task
    image has (or lacks). Ported from harbor-hub's audit runner.

    uv pinned by version and hashes, the client by `pin`'s hashes, its
    dependencies by `pin`'s cutoff alone, all from `pin`'s index (PyPI by
    default). The image's own pip / uv settings (an offline wheelhouse,
    `no-index`, …) stay the agent's: this install alone drops every PIP_* /
    UV_* variable, reads no pip config file and runs uv with `--no-config`,
    as ensurepip does for pip."""
    uv_req = shlex.quote(_requirement("uv", UV, UV_HASHES))
    client_req = shlex.quote(_requirement("sub-pool-client", pin.version, pin.sha256))
    index = shlex.quote(pin.index_url) if pin.index_url else None
    return (
        "set -euo pipefail; "
        "unset $(env | sed -n "
        "'s/^\\(PIP_[A-Za-z0-9_]*\\)=.*/\\1/p; s/^\\(UV_[A-Za-z0-9_]*\\)=.*/\\1/p'); "
        "export PIP_CONFIG_FILE=/dev/null; "
        f'venv="{VENV}"; '
        'bootstrap_venv="/opt/subpool-bootstrap-venv"; '
        # An apt source out of the sandbox's reach (say, an image's CUDA repo)
        # fails `apt-get update`: install from what it could fetch over https.
        "apt_install() { export DEBIAN_FRONTEND=noninteractive; "
        'if ! { apt-get update && apt-get install -y "$@"; }; then '
        + APT_HTTPS + 'apt-get update || true; apt-get install -y "$@"; fi; }; '
        'python_bin="$(command -v python3 || command -v python || true)"; '
        'if [ -z "$python_bin" ]; then '
        "if command -v apt-get >/dev/null 2>&1; then apt_install python3 python3-venv; "
        "elif command -v apk >/dev/null 2>&1; then apk add --no-cache python3 py3-pip; "
        'else echo "Python 3 is required for sub-pool-client" >&2; exit 127; fi; '
        'python_bin="$(command -v python3 || command -v python || true)"; '
        "fi; "
        'if [ ! -x "$bootstrap_venv/bin/python" ]; then '
        'if ! "$python_bin" -m venv "$bootstrap_venv"; then '
        'rm -rf "$bootstrap_venv"; '
        "if command -v apt-get >/dev/null 2>&1; then apt_install python3-venv; "
        "elif command -v apk >/dev/null 2>&1; then apk add --no-cache py3-pip; "
        'else echo "The Python venv module is required for sub-pool-client" >&2; exit 127; fi; '
        '"$python_bin" -m venv "$bootstrap_venv"; '
        "fi; fi; "
        f"printf '%s\\n' {uv_req} > \"$bootstrap_venv/uv.txt\"; "
        # Task images may export their own site-packages via PYTHONPATH:
        # isolated mode + a forced reinstall keeps uv inside this venv.
        '"$bootstrap_venv/bin/python" -I -m pip install --upgrade --force-reinstall '
        + (f"--index-url {index} " if index else "")
        + '--no-cache-dir --require-hashes -r "$bootstrap_venv/uv.txt"; '
        'test -x "$bootstrap_venv/bin/uv"; '
        # An image without Python 3.12 gets uv's build from its GitHub release
        # (uv's own default is Astral's mirror of it), which allow-lists more
        # often have.
        'UV_PYTHON_INSTALL_DIR="/opt/subpool-python" '
        f'UV_PYTHON_INSTALL_MIRROR="{PYTHON_BUILDS}" '
        '"$bootstrap_venv/bin/uv" venv --no-config --allow-existing --python 3.12 "$venv"; '
        f"printf '%s\\n' {client_req} > \"$bootstrap_venv/sub-pool-client.txt\"; "
        # --reinstall: in a venv already there (a rerun, an image's) every
        # package the client needs comes from within the cutoff too.
        '"$bootstrap_venv/bin/uv" pip install --no-config --python "$venv/bin/python" '
        + (f"--default-index {index} " if index else "")
        + f'--no-cache --reinstall --exclude-newer {shlex.quote(pin.exclude_newer)} '
        '-r "$bootstrap_venv/sub-pool-client.txt"; '
        'chmod -R a+rX "$venv"'
    )


# Set on the host, where Harbor flags can't change it (though `--ae
# X=${VAR}` reads the host's environment: a runner refuses that in untrusted
# flags): the agents take the pool URL and key from `--ae` alone, never from
# the host's environment or ~/.sub-pool/cli.toml (`--ak subpool_key` is
# refused). For a shared runner, whose own key must not end up in a sandbox.
AE_ONLY_ENV = "SUB_POOL_HARBOR_AE_ONLY"


def _host_switch(name: str) -> bool:
    """On for any value but unset, empty or a recognised false: a typo
    leaves a safety switch on."""
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no", "off")


def pool_env(extra_env: dict[str, str] | None, key_name: str | None) -> dict[str, str]:
    """SUB_POOL_URL / SUB_POOL_KEY for the sandbox, in order: the agent's own
    extra_env (`--ae`), the named key from the host's cli.toml
    (`--ak subpool_key=NAME`), the host environment, the host's default
    cli.toml key; `--ae` alone with AE_ONLY_ENV set. Raises ValueError when
    none supplies both — better at construction than as a failed lease
    inside every trial."""
    extra = dict(extra_env or {})
    url, key = extra.get(URL_ENV), extra.get(KEY_ENV)
    if _host_switch(AE_ONLY_ENV):
        if key_name:
            raise ValueError(f"--ak subpool_key reads the host's cli.toml, which "
                             f"{AE_ONLY_ENV} rules out")
        if not (url and key):
            raise ValueError(f"{AE_ONLY_ENV} is set: pass both "
                             "`--ae SUB_POOL_URL=…` and `--ae SUB_POOL_KEY=…`")
    elif not (url and key):
        from sub_pool_client._cli_core import Config, KeyChoiceError
        try:
            cfg = Config.load(key_name) if key_name else None
        except KeyChoiceError as e:
            raise ValueError(str(e)) from None
        if cfg is not None:
            url, key = url or cfg.pool_url, key or cfg.api_key
        url = url or os.environ.get(URL_ENV)
        key = key or os.environ.get(KEY_ENV)
        if not (url and key):
            cfg = Config.load()
            if cfg is not None:
                url, key = url or cfg.pool_url, key or cfg.api_key
    if not (url and key):
        raise ValueError(
            "sub-pool agent needs SUB_POOL_URL and SUB_POOL_KEY: pass them with "
            "`--ae SUB_POOL_URL=… --ae SUB_POOL_KEY=…`, pick a saved key with "
            "`--ak subpool_key=NAME`, export them, or run `sp-claude --setup`")
    return {**extra, URL_ENV: url, KEY_ENV: key, HARBOR_ENV: "1"}


def _wraps(sp: str, var: str) -> str:
    """Shell test: the file at "$<var>" is a sub-pool wrapper: ours, an older
    client's or Env Hub's own (each runs the venv's `sp`; only ours carry a
    mark)."""
    return f'grep -qF "{VENV}/bin/{sp}" "${var}"'


# Each wrapper carries a mark: run() refuses to start without the current one.
CLAUDE_WRAPPER_MARK = "# sub-pool-client: claude on a sub-pool lease"
CLAUDE_WRAPPER = r"""#!/bin/sh
# sub-pool-client: claude on a sub-pool lease
set -eu

export SUB_POOL_HARBOR="${SUB_POOL_HARBOR:-1}"
# On an account swap, hand the running claude the new credentials (hot)
# rather than restart it on a copy of the session (cold), which Harbor would
# read as a second session with a second final result.
export SUB_POOL_SWAP_MODE="${SUB_POOL_SWAP_MODE:-hot}"
direct="$HOME/.local/bin/claude-harbor-direct"
sp_claude="/opt/subpool-client-venv/bin/sp-claude"
harbor_sessions="${CLAUDE_CONFIG_DIR:-/logs/agent/sessions}"
pool_home="$HOME/.sub-pool/claude-home"

# Keep Harbor's session/trajectory locations visible through sp-claude's
# temporary CLAUDE_CONFIG_DIR. The OAuth credential itself stays private to
# sp-claude and is never copied into the job output.
mkdir -p "$pool_home"
for name in debug projects shell-snapshots todos skills; do
    mkdir -p "$harbor_sessions/$name"
    if [ ! -e "$pool_home/$name" ] && [ ! -L "$pool_home/$name" ]; then
        ln -s "$harbor_sessions/$name" "$pool_home/$name"
    fi
done

# Harbor registers the task's MCP servers in its own .claude.json; sp-claude
# runs on the pool home's copy, so carry them over (Harbor's entries win).
if [ -f "$harbor_sessions/.claude.json" ]; then
    /opt/subpool-client-venv/bin/python -m sub_pool_client._harbor_common \
        merge-claude-mcp "$harbor_sessions/.claude.json" "$pool_home" || true
fi

exec "$sp_claude" --claude-bin "$direct" -- "$@"
"""

CLAUDE_DIRECT = "$HOME/.local/bin/claude-harbor-direct"
# As the agent: put the wrapper at ~/.local/bin/claude, the path
# ClaudeCode.run() puts first. What Harbor installed there moves aside (again
# on a reinstall), a wrapper already there (a rerun; an image built with an
# older client's install) keeps the claude it runs; an image's own claude
# elsewhere on PATH is linked, so absolute-path callers still work. Never
# written through a symlink: that would overwrite Claude Code itself.
CLAUDE_SWAP = (
    "set -euo pipefail; "
    'mkdir -p "$HOME/.local/bin"; export PATH="$HOME/.local/bin:$PATH"; '
    f'wrapped="$HOME/.local/bin/claude"; direct="{CLAUDE_DIRECT}"; '
    'if [ -e "$wrapped" ] || [ -L "$wrapped" ]; then '
    f'if ! {_wraps("sp-claude", "wrapped")}; then rm -f "$direct"; mv "$wrapped" "$direct"; fi; '
    'elif [ ! -e "$direct" ]; then '
    'real="$(command -v claude || true)"; '
    'if [ -z "$real" ]; then echo "claude binary not found on PATH" >&2; exit 127; fi; '
    'ln -s "$real" "$direct"; '
    "fi; "
    f'if {_wraps("sp-claude", "direct")}; then '
    'echo "$direct is a sub-pool wrapper, not claude" >&2; exit 1; fi; '
    'rm -f "$wrapped"; '
    f"printf '%s' {shlex.quote(CLAUDE_WRAPPER)} > \"$wrapped\"; "
    'chmod 755 "$wrapped"; '
    '"$direct" --version; '
    f'"{VENV}/bin/sp-claude" --help >/dev/null'
)

# `__DIRECT__` is replaced with the preserved codex binary at install time.
CODEX_WRAPPER_MARK = "# sub-pool-client: codex on a sub-pool lease"
CODEX_WRAPPER = r"""#!/bin/sh
# sub-pool-client: codex on a sub-pool lease
set -eu

direct="__DIRECT__"
if [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then
    exec "$direct" --version
fi

# sp-codex points codex at its own temporary CODEX_HOME. Link in what Harbor
# put in its CODEX_HOME — the config (MCP servers, base URL), the skills — and
# the sessions dir Harbor copies the trajectory from when the run ends. The
# leased auth.json stays private to sp-codex. codex still runs if a link
# can't be made.
if [ -n "${CODEX_HOME:-}" ] && [ -n "${HOME:-}" ]; then
    pool_home="$HOME/.sub-pool/codex-home"
    mkdir -p "$pool_home" "$CODEX_HOME/sessions" || true
    for name in config.toml skills sessions; do
        if [ -e "$CODEX_HOME/$name" ] && [ ! -e "$pool_home/$name" ] && [ ! -L "$pool_home/$name" ]; then
            ln -s "$CODEX_HOME/$name" "$pool_home/$name" || true
        fi
    done
fi

exec /opt/subpool-client-venv/bin/sp-codex --codex-bin "$direct" -- "$@"
"""

NVM = "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; "
# Harbor's own test for an image whose codex comes from the system's npm.
MUSL = "ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]"
# Harbor installs codex with nvm as the agent user, in that user's HOME: as
# the agent, find it the way Codex.run() does.
CODEX_FIND = (
    NVM + 'real="$(command -v codex || true)"; '
    'if [ -z "$real" ]; then echo "codex binary not found on PATH" >&2; exit 127; fi; '
    'echo "$real"'
)
# As root, with $CODEX from CODEX_FIND: rename codex in place (it is a Node
# ESM launcher that finds its native payload relative to its own directory);
# when $CODEX is a wrapper already (a rerun; an image built with an older
# client's or Env Hub's install), take the codex it runs. Then put the
# wrapper at every path that could win: $CODEX and the /usr/local/bin
# symlink Harbor creates. Prints the renamed binary.
CODEX_SWAP = (
    "set -euo pipefail; "
    f'if {_wraps("sp-codex", "CODEX")}; then '
    # `direct="…"` in sub-pool-client's; `--codex-bin <path> --` in Env Hub's
    # and the first client's.
    r"""direct="$(sed -n -e 's/^direct="\(.*\)"$/\1/p' """
    r"""-e 's/^exec .*--codex-bin \([^"][^ ]*\) --.*/\1/p' "$CODEX")"; """
    "else "
    'resolved="$(readlink -f "$CODEX")"; '
    'direct="$(dirname "$resolved")/codex-harbor-direct"; '
    'if [ "$resolved" != "$direct" ]; then mv -f "$resolved" "$direct"; chmod 755 "$direct"; fi; '
    "fi; "
    f'if [ ! -x "$direct" ] || {_wraps("sp-codex", "direct")}; then '
    'echo "no codex behind the wrapper at $CODEX" >&2; exit 1; fi; '
    'for target in "$CODEX" /usr/local/bin/codex; do '
    # Not `[ … ] && continue`: under set -e that AND-list fails the script.
    'if [ "$target" = "$direct" ]; then continue; fi; '
    'rm -f "$target"; '
    f'"{VENV}/bin/python" -c \'import pathlib, sys; '
    "p = pathlib.Path(sys.argv[1]); "
    "p.write_text(sys.argv[2].replace(\"__DIRECT__\", sys.argv[3])); "
    "p.chmod(0o755)' "
    f'"$target" {shlex.quote(CODEX_WRAPPER)} "$direct"; '
    "done; "
    'echo "$direct"'
)
# As the agent, with node from its nvm: the renamed codex ($DIRECT) and
# sp-codex both run.
CODEX_CHECK = (
    "set -euo pipefail; " + NVM + '"$DIRECT" --version; '
    f'"{VENV}/bin/sp-codex" --help >/dev/null'
)

AGY_WRAPPER_MARK = "# sub-pool-client: agy on a sub-pool lease"
AGY_WRAPPER = r"""#!/bin/sh
# sub-pool-client: agy on a sub-pool lease
set -eu

direct="$HOME/.local/bin/agy-harbor-direct"
# An update would put agy itself where this wrapper is.
export AGY_CLI_DISABLE_AUTO_UPDATE=true
if [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then
    exec "$direct" --version
fi

export SUB_POOL_HARBOR="${SUB_POOL_HARBOR:-1}"
# Credentials that would take agy off the lease (sp-antigravity drops
# AGY_ADC_AUTH itself).
unset GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_GEMINI_BASE_URL
for name in $(env | sed -n 's/^\(AGY_LLM_GATEWAY_[A-Za-z0-9_]*\)=.*/\1/p'); do
    unset "$name"
done

# sp-antigravity lays agy's state dir out from its pool home, one session at
# a time. Make that home the one Harbor uses: agy gets the settings and skills
# Harbor wrote, and writes its transcripts where Harbor collects them.
state="$HOME/.gemini/antigravity-cli"
pool_home="$HOME/.sub-pool/antigravity-home"
mkdir -p "$state" "$HOME/.sub-pool"
if [ ! -e "$pool_home" ] && [ ! -L "$pool_home" ]; then
    ln -s "$state" "$pool_home"
fi

exec /opt/subpool-client-venv/bin/sp-antigravity --agy-bin "$direct" -- "$@"
"""

# As the agent: Harbor installs agy at ~/.local/bin/agy. Rename it in place,
# then put the wrapper there. A rerun keeps the wrapper, and renames a fresh
# agy found there (a reinstall) again.
AGY_SWAP = (
    "set -euo pipefail; "
    'agy="$HOME/.local/bin/agy"; direct="$HOME/.local/bin/agy-harbor-direct"; '
    'if [ ! -e "$agy" ]; then echo "agy not found at $agy" >&2; exit 127; fi; '
    f'if ! {_wraps("sp-antigravity", "agy")}; then mv -f "$agy" "$direct"; fi; '
    f"printf '%s' {shlex.quote(AGY_WRAPPER)} > \"$agy\"; "
    'chmod 755 "$agy"; '
    '"$direct" --version; '
    f'"{VENV}/bin/sp-antigravity" --help >/dev/null'
)

# What each agent's run() invokes, resolved as it resolves it (shell that
# prints the path).
CLAUDE_RUNS = 'export PATH="$HOME/.local/bin:$PATH"; command -v claude'
CODEX_RUNS = NVM + "command -v codex"
AGY_RUNS = 'echo "$HOME/.local/bin/agy"'


def wrapped_check(runs: str, mark: str) -> str:
    """As the agent: exits 0 only when what `runs` prints is sub-pool's
    wrapper (`mark`)."""
    return f'p="$({runs})" && [ -n "$p" ] && grep -qF {shlex.quote(mark)} "$p"'


def merge_claude_mcp(src: Path, home: Path) -> None:
    """Merge `mcpServers` from Harbor's .claude.json into the pool home's,
    seeding the pool home first so onboarding state is still in place.

    Acquires the same `claude_home_lock(home)` used by `sp-claude`'s session
    init/commit so concurrent session exits cannot overwrite Harbor's entries.
    """
    from sub_pool_client._cli_provider import CLAUDE
    from sub_pool_client._shared import claude_home_lock

    home.mkdir(parents=True, exist_ok=True)
    if CLAUDE.init_home is not None:
        CLAUDE.init_home(home)
    try:
        raw_src = src.read_text()
    except FileNotFoundError:
        return
    except OSError as e:
        print(f"sub-pool: failed to read Harbor MCP config {src}: {e}", file=sys.stderr)
        return
    try:
        theirs = json.loads(raw_src).get("mcpServers") or {}
    except (ValueError, AttributeError) as e:
        print(f"sub-pool: failed to parse Harbor MCP config {src}: {e}", file=sys.stderr)
        return
    if not isinstance(theirs, dict) or not theirs:
        return
    dst = home / ".claude.json"
    with claude_home_lock(home):
        if dst.exists():
            try:
                ours = json.loads(dst.read_text())
            except (OSError, ValueError) as e:
                print(f"sub-pool: failed to read pool MCP config {dst}: {e}", file=sys.stderr)
                return
            if not isinstance(ours, dict):
                print(f"sub-pool: pool MCP config {dst} is not a JSON object", file=sys.stderr)
                return
        else:
            ours = {}
        servers = ours.get("mcpServers") if isinstance(ours.get("mcpServers"), dict) else {}
        ours["mcpServers"] = {**servers, **theirs}
        tmp = dst.with_name(dst.name + ".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd, 0o600)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(ours, indent=2))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        os.replace(tmp, dst)


if __name__ == "__main__":  # pragma: no cover - exercised inside the sandbox
    if len(sys.argv) == 4 and sys.argv[1] == "merge-claude-mcp":
        merge_claude_mcp(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit("usage: python -m sub_pool_client._harbor_common "
                 "merge-claude-mcp SRC HOME")
