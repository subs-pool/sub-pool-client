"""Find `agy` (Antigravity CLI), or install it the way Google's installer does.

Google's install script for the Antigravity CLI reads a
per-platform manifest from its release server, downloads the build it names,
checks the manifest's SHA-512 and copies the binary to `~/.local/bin/agy`.
This does the same steps, in-process, so `sp-antigravity` works on a machine
that never had agy: same source, same checksum check, same destination, and
the same last step, `agy install`, which puts that directory on PATH in the
user's shell rc files. So a plain `agy` afterwards is the same binary, and
agy's own background self-update keeps it current.

Downloads honor HTTPS_PROXY / ALL_PROXY like the rest of the session.
"""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import httpx

# The release server Google's installer uses (DOWNLOAD_BASE_URL there).
RELEASE_BASE = os.environ.get(
    "SP_AGY_RELEASE_BASE",
    "https://antigravity-cli-auto-updater-974169037036.us-central1.run.app",
)
DEFAULT_DIR = Path.home() / ".local" / "bin"
# Refuse a build larger than this (agy is ~230 MB on macOS today).
MAX_BYTES = 1024 * 1024 * 1024


class AgyInstallError(Exception):
    pass


def platform_id() -> str:
    """The manifest name for this machine, as Google's installer computes it."""
    system = platform.system()
    if system == "Darwin":
        os_name = "darwin"
    elif system == "Linux":
        os_name = "android" if hasattr(sys, "getandroidapilevel") else "linux"
    else:
        raise AgyInstallError(f"agy has no build for {system} here")
    machine = platform.machine().lower()
    arch = {"x86_64": "amd64", "amd64": "amd64", "arm64": "arm64", "aarch64": "arm64"}.get(machine)
    if arch is None:
        raise AgyInstallError(f"agy has no build for {machine}")
    if os_name == "linux" and _is_musl():
        return f"linux_{arch}_musl"
    return f"{os_name}_{arch}"


def _is_musl() -> bool:
    if any(Path(p).exists() for p in ("/lib/libc.musl-x86_64.so.1", "/lib/libc.musl-aarch64.so.1")):
        return True
    libc, _ = platform.libc_ver()
    return libc not in ("glibc", "") and "musl" in libc.lower()


def find(configured: str | None) -> str | None:
    """`configured` (a path or a name on PATH), else agy on PATH, else the
    installer's default location. None when there's none."""
    if configured:
        p = Path(configured).expanduser()
        if os.sep in configured and p.is_file() and os.access(p, os.X_OK):
            return str(p)
        hit = shutil.which(configured)
        if hit:
            return hit
        if configured != "agy":
            return None
    hit = shutil.which("agy")
    if hit:
        return hit
    default = DEFAULT_DIR / "agy"
    if default.is_file() and os.access(default, os.X_OK):
        return str(default)
    return None


def _client() -> httpx.Client:
    proxy = None
    for k in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        v = (os.environ.get(k) or "").strip()
        if v:
            proxy = v if "://" in v else "http://" + v
            break
    return httpx.Client(proxy=proxy, timeout=httpx.Timeout(120.0, connect=20.0),
                        follow_redirects=True, trust_env=False)


def manifest(client: httpx.Client, plat: str) -> dict:
    try:
        r = client.get(f"{RELEASE_BASE}/manifests/{plat}.json")
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as e:
        raise AgyInstallError(f"couldn't read agy's release manifest: {e}") from None
    if not (isinstance(data, dict) and isinstance(data.get("url"), str)
            and isinstance(data.get("sha512"), str)):
        raise AgyInstallError("agy's release manifest is malformed")
    return data


def _download(client: httpx.Client, url: str, dest: Path) -> str:
    """Stream `url` into `dest`; returns its SHA-512 hex digest."""
    h = hashlib.sha512()
    n = 0
    try:
        with client.stream("GET", url) as r, open(dest, "wb") as f:
            r.raise_for_status()
            for chunk in r.iter_bytes():
                n += len(chunk)
                if n > MAX_BYTES:
                    raise AgyInstallError("agy download is larger than expected")
                h.update(chunk)
                f.write(chunk)
    except httpx.HTTPError as e:
        raise AgyInstallError(f"agy download failed: {e}") from None
    return h.hexdigest()


def _unpack(payload: Path, url: str, out: Path) -> None:
    """The binary out of the download: a .tar.gz holds it as `antigravity`."""
    if ".tar.gz" not in url:
        os.replace(payload, out)
        return
    try:
        with tarfile.open(payload, mode="r:gz") as tar:
            member = tar.getmember("antigravity")
            src = tar.extractfile(member) if member.isfile() else None
            if src is None:
                raise AgyInstallError("agy archive has no binary")
            with src, open(out, "wb") as f:
                shutil.copyfileobj(src, f)
    except (tarfile.TarError, KeyError) as e:
        raise AgyInstallError(f"couldn't unpack agy: {e}") from None


def install(dest_dir: Path = DEFAULT_DIR, *, client: httpx.Client | None = None,
            echo=print) -> Path:
    """Download, verify and install agy to `dest_dir/agy`. Returns the path."""
    plat = platform_id()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "agy"
    own = client is None
    client = client or _client()
    work = Path(tempfile.mkdtemp(dir=dest_dir, prefix=".agy-install-"))
    try:
        m = manifest(client, plat)
        version = m.get("version") or "latest"
        echo(f"Downloading agy {version} ({plat}) from Google…")
        payload = work / "payload"
        digest = _download(client, m["url"], payload)
        if digest.lower() != m["sha512"].strip().lower():
            raise AgyInstallError(
                "agy download doesn't match the manifest's checksum — not installed")
        binary = work / "agy"
        _unpack(payload, m["url"], binary)
        os.chmod(binary, 0o755)
        os.replace(binary, dest)
    finally:
        if own:
            client.close()
        shutil.rmtree(work, ignore_errors=True)
    if platform.system() == "Darwin":
        subprocess.run(["xattr", "-d", "com.apple.quarantine", str(dest)],
                       capture_output=True, check=False)
    echo(f"Installed agy to {dest}")
    _configure_shell(dest, dest_dir, echo)
    return dest


def _configure_shell(dest: Path, dest_dir: Path, echo) -> None:
    """agy's own `install` step, as Google's script runs it: adds `dest_dir`
    to PATH in the shell rc files (and drops stale agy aliases). Its notes go
    to stderr; a failure is reported but, as in the script, not fatal."""
    cmd = [str(dest), "install"]
    if dest_dir.resolve() != DEFAULT_DIR.resolve():
        cmd += ["--dir", str(dest_dir)]
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=sys.stderr,
                           stderr=sys.stderr, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        echo(f"`agy install` (shell PATH setup) didn't run: {e}")
        return
    if r.returncode != 0:
        echo(f"`agy install` (shell PATH setup) exited {r.returncode}; "
             "agy itself is installed")


__all__ = ["AgyInstallError", "find", "install", "manifest", "platform_id"]
