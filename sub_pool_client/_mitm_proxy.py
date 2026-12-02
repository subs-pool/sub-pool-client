"""Loopback HTTPS proxy that lets `agy` (Antigravity CLI) run on a leased token.

agy reads its OAuth token from a file ONCE at start and never re-reads it, so
the file-rewrite trick sp-claude/codex use can't rotate or swap it, and it
has no base-URL option the way muse does. What it does honor is `HTTPS_PROXY`
plus `AGY_CA_CERT` (an extra CA it trusts). So the session:

  * gives agy a token file holding a random per-session placeholder (no
    refresh_token, expiry far ahead, so agy never tries to refresh it);
  * runs agy with `HTTPS_PROXY` pointing here and `AGY_CA_CERT` at a CA
    minted for this session only (key never leaves memory/0600 temp files);
  * terminates TLS for the Google hosts that carry agy's bearer
    (`MITM_HOSTS`), replaces `Bearer <placeholder>` with the CURRENT lease's
    access token, and forwards the request — read per request from the same
    `current` container the refresh/swap machinery advances, so a rotation
    or a swap takes effect on the next request with no restart;
  * blind-tunnels every other host (telemetry, and anything agy's own shell
    commands fetch through the inherited `HTTPS_PROXY`). Those don't trust
    our CA, so they must never be intercepted.

Everything leaves through the user's own proxy when one was configured
(`HTTPS_PROXY` / `ALL_PROXY` before we replaced it): http:// or socks5://.

Upstream answers acted on before agy sees them:

  * 401 on a swapped bearer → pull the current token from the pool and replay
    once; still 401 → report it, swap, replay.
  * 429 → ask the pool to re-read the account's quota (QuotaCheck). If the
    account can no longer serve the request's model, swap and replay; if it
    can, it was a short rate limit and agy's own backoff gets the 429.

Requests are self-contained (each carries the whole conversation), so a
replay on another account is safe. Nothing here logs a token or a body.
"""
from __future__ import annotations

import asyncio
import datetime
import hmac
import ipaddress
import json
import logging
import os
import secrets
import ssl
import struct
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from sub_pool_client._api_proxy import (
    _HOP,
    MAX_HEADER_BYTES,
    _BadRequest,
    _read_request,
    _Request,
    _write_full,
    _write_stream,
    error_message,
)

log = logging.getLogger(__name__)

# The hosts agy sends its bearer to (observed on agy 1.5.21: cloudcode-pa for
# every model / quota / settings call, aicode for config, www.googleapis.com
# for userinfo). Staging variants of cloudcode-pa ride the suffix rule.
MITM_HOSTS = frozenset({
    "cloudcode-pa.googleapis.com",
    "daily-cloudcode-pa.googleapis.com",
    "aicode.googleapis.com",
    "www.googleapis.com",
    "oauth2.googleapis.com",
})

PLACEHOLDER_PREFIX = "sp-local-"


def intercepts(host: str) -> bool:
    host = host.lower().rstrip(".")
    return host in MITM_HOSTS or host.endswith("-cloudcode-pa.googleapis.com")


def new_placeholder() -> str:
    return PLACEHOLDER_PREFIX + secrets.token_urlsafe(32)


# ----------------------------------------------------------------- upstream

class UpstreamError(Exception):
    """The user's own proxy could not be used."""


def upstream_from_env(env: dict[str, str]) -> str | None:
    """The proxy the user had configured for HTTPS, before we replace it."""
    for k in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        v = (env.get(k) or "").strip()
        if v:
            if "://" not in v:
                v = "http://" + v
            return v
    return None


def without_intercepted(no_proxy: str) -> str:
    """`NO_PROXY` minus the entries that would send agy's bearer hosts
    around the proxy (it would put the placeholder on the wire and 401)."""
    keep = []
    for raw in no_proxy.split(","):
        e = raw.strip()
        if not e:
            continue
        bare = e.lstrip("*").lstrip(".").lower()
        if e == "*" or any(h == bare or h.endswith("." + bare) for h in MITM_HOSTS) \
                or bare.endswith("cloudcode-pa.googleapis.com"):
            continue
        keep.append(e)
    return ",".join(keep)


def check_upstream(url: str) -> None:
    """Raise UpstreamError unless `url` is a usable proxy URL. agy would only
    say "EOF" on a dead upstream, so the session checks first."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "socks5", "socks5h") or not parts.hostname:
        raise UpstreamError(f"unsupported proxy {_redact(url)} (use http:// or socks5://)")


async def probe_upstream(url: str, timeout: float = 5.0) -> None:
    parts = urlsplit(url)
    try:
        _r, w = await asyncio.wait_for(
            asyncio.open_connection(parts.hostname, parts.port or _default_port(parts.scheme)),
            timeout=timeout)
    except (TimeoutError, OSError) as e:
        raise UpstreamError(f"can't reach your proxy {_redact(url)}: {e or type(e).__name__}") from None
    w.close()


def _default_port(scheme: str) -> int:
    return 1080 if scheme.startswith("socks") else 8080


def _redact(url: str) -> str:
    p = urlsplit(url)
    host = p.hostname or ""
    return f"{p.scheme}://{host}:{p.port}" if p.port else f"{p.scheme}://{host}"


async def dial(host: str, port: int, upstream: str | None,
               timeout: float = 30.0) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """A TCP stream to host:port, through `upstream` when set."""
    if upstream is None:
        return await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
    p = urlsplit(upstream)
    r, w = await asyncio.wait_for(
        asyncio.open_connection(p.hostname, p.port or _default_port(p.scheme)), timeout)
    try:
        if p.scheme.startswith("socks5"):
            await _socks5_connect(r, w, host, port, p.username, p.password)
        else:
            auth = ""
            if p.username:
                import base64
                cred = f"{p.username}:{p.password or ''}".encode()
                auth = f"Proxy-Authorization: Basic {base64.b64encode(cred).decode()}\r\n"
            w.write(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n{auth}\r\n".encode())
            await w.drain()
            head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), timeout)
            first = head.split(b"\r\n", 1)[0]
            status = first.split(b" ")
            if len(status) < 2 or status[1] != b"200":
                raise UpstreamError(f"proxy refused CONNECT {host}:{port}: "
                                    f"{first.decode('latin-1')[:80]}")
    except BaseException:
        w.close()
        raise
    return r, w


async def _socks5_connect(r, w, host, port, user, password) -> None:
    methods = b"\x00\x02" if user else b"\x00"
    w.write(b"\x05" + bytes([len(methods)]) + methods)
    await w.drain()
    ver, method = await r.readexactly(2)
    if ver != 5 or method == 0xFF:
        raise UpstreamError("socks5 proxy refused every auth method")
    if method == 2:
        u, pw = (user or "").encode(), (password or "").encode()
        w.write(b"\x01" + bytes([len(u)]) + u + bytes([len(pw)]) + pw)
        await w.drain()
        if (await r.readexactly(2))[1] != 0:
            raise UpstreamError("socks5 proxy rejected the username/password")
    hb = host.encode("idna")
    w.write(b"\x05\x01\x00\x03" + bytes([len(hb)]) + hb + struct.pack(">H", port))
    await w.drain()
    head = await r.readexactly(4)
    if head[1] != 0:
        raise UpstreamError(f"socks5 proxy could not reach {host}:{port} (code {head[1]})")
    alen = {1: 4, 4: 16}.get(head[3])
    if alen is None:
        alen = (await r.readexactly(1))[0]
    await r.readexactly(alen + 2)


async def _pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError, OSError):
        pass
    finally:
        try:
            w.close()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------- certs

class SessionCA:
    """A CA that exists for one session: its key stays in memory, leaf keys
    in a 0700 temp dir removed with the session."""

    VALID = datetime.timedelta(days=30)

    def __init__(self, workdir: Path):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID

        self._x509, self._hashes, self._ser, self._ec, self._oid = (
            x509, hashes, serialization, ec, NameOID)
        self.dir = workdir
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.UTC)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,
                                             "sp-antigravity session CA")])
        self._name = name
        self._cert = (
            x509.CertificateBuilder()
            .subject_name(name).issuer_name(name)
            .public_key(self._key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + self.VALID)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            # Key identifiers: strict verifiers (Python 3.13's default
            # VERIFY_X509_STRICT) reject a chain without them.
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(
                self._key.public_key()), critical=False)
            .add_extension(x509.KeyUsage(
                digital_signature=True, key_cert_sign=True, crl_sign=True,
                content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False,
                encipher_only=False, decipher_only=False), critical=True)
            .sign(self._key, hashes.SHA256()))
        self.cert_path = self.dir / "ca.pem"
        self._write(self.cert_path, self._cert.public_bytes(serialization.Encoding.PEM))
        self._ctx: dict[str, ssl.SSLContext] = {}

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)

    def server_context(self, host: str) -> ssl.SSLContext:
        ctx = self._ctx.get(host)
        if ctx is not None:
            return ctx
        x509, ser = self._x509, self._ser
        key = self._ec.generate_private_key(self._ec.SECP256R1())
        now = datetime.datetime.now(datetime.UTC)
        try:
            san = x509.IPAddress(ipaddress.ip_address(host))
        except ValueError:
            san = x509.DNSName(host)
        cert = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(self._oid.COMMON_NAME, host)]))
            .issuer_name(self._name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + self.VALID)
            .add_extension(x509.SubjectAlternativeName([san]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(
                self._key.public_key()), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(
                key.public_key()), critical=False)
            .add_extension(x509.KeyUsage(
                digital_signature=True, key_cert_sign=False, crl_sign=False,
                content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False,
                encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage(
                [x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(self._key, self._hashes.SHA256()))
        stem = secrets.token_hex(8)
        cp, kp = self.dir / f"{stem}.crt", self.dir / f"{stem}.key"
        self._write(cp, cert.public_bytes(ser.Encoding.PEM)
                    + self._cert.public_bytes(ser.Encoding.PEM))
        self._write(kp, key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8,
                                          ser.NoEncryption()))
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(str(cp), str(kp))
        # HTTP/1.1 only: the request is parsed and re-sent, not relayed as h2.
        ctx.set_alpn_protocols(["http/1.1"])
        for p in (cp, kp):
            p.unlink(missing_ok=True)
        self._ctx[host] = ctx
        return ctx


# --------------------------------------------------------------------- proxy

def request_model(body: bytes) -> str:
    """`model` of a cloudcode-pa generate request; "" when there is none."""
    try:
        data = json.loads(body or b"null")
    except ValueError:
        return ""
    m = data.get("model") if isinstance(data, dict) else None
    return m if isinstance(m, str) else ""


class MitmProxy:
    """See the module docstring.

    `current` is the session's `{"lease": …}`; the real token is
    `current["lease"]["access_token"]`. Callbacks, all keyed by the lease id
    the failing request went out on:

      refresh(lease_id) -> pull the current token from the pool
      quota_check(lease_id, model) -> can this account still serve `model`
      report(lease_id, code, message) -> report-error
      swap_from(lease_id, reason, model) -> swap away (no-op if already moved)
    """

    def __init__(
        self, current: dict, *,
        ca: SessionCA,
        placeholder: str,
        refresh: Callable[[str], Awaitable[None]],
        quota_check: Callable[[str, str], Awaitable[bool]],
        report: Callable[[str, str, str], Awaitable[None]],
        swap_from: Callable[[str, str, str], Awaitable[None]],
        upstream: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self._current = current
        self.ca = ca
        self.placeholder = placeholder
        self._refresh = refresh
        self._quota_check = quota_check
        self._report = report
        self._swap_from = swap_from
        self.upstream = upstream
        self._client = client or httpx.AsyncClient(
            proxy=upstream, timeout=httpx.Timeout(None, connect=30.0),
            follow_redirects=False, trust_env=False,
        )
        self._owns_client = client is None
        self._server: asyncio.AbstractServer | None = None
        self._reported: set[tuple[str, str]] = set()
        self._tasks: set[asyncio.Task] = set()
        self.port = 0
        self.stats = {"swapped": 0, "tunneled": 0}

    async def start(self) -> str:
        self._server = await asyncio.start_server(
            self._handle, host="127.0.0.1", port=0, limit=MAX_HEADER_BYTES)
        self.port = self._server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{self.port}"

    async def aclose(self) -> None:
        if self._server is not None:
            self._server.close()
        for t in list(self._tasks):
            t.cancel()
        if self._server is not None:
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=2.0)
            except (TimeoutError, Exception):  # noqa: BLE001
                pass
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------- CONNECT

    async def _handle(self, reader: asyncio.StreamReader,
                      writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            method, target, _ = head.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)
            if method.upper() != "CONNECT":
                await _write_full(writer, 405, [], b"sp-antigravity proxy: CONNECT only\n",
                                  keep_alive=False)
                return
            host, _, port_s = target.rpartition(":")
            host = host.strip("[]")
            port = int(port_s)
            if intercepts(host) and port == 443:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await writer.drain()
                await writer.start_tls(self.ca.server_context(host))
                await self._serve_tls(host, reader, writer)
            else:
                await self._tunnel(host, port, reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                ssl.SSLError, ValueError):
            pass
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("proxy connection failed", exc_info=True)
        finally:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
            if task is not None:
                self._tasks.discard(task)

    async def _tunnel(self, host: str, port: int, reader, writer) -> None:
        try:
            ur, uw = await dial(host, port, self.upstream)
        except (TimeoutError, OSError, UpstreamError) as e:
            log.info("tunnel to %s:%d failed: %s", host, port, e)
            await _write_full(writer, 502, [], b"", keep_alive=False)
            return
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await writer.drain()
        self.stats["tunneled"] += 1
        await asyncio.gather(_pipe(reader, uw), _pipe(ur, writer))

    # ---------------------------------------------------------- intercepted

    async def _serve_tls(self, host: str, reader, writer) -> None:
        while True:
            try:
                req = await _read_request(reader, writer)
            except _BadRequest:
                await _write_full(writer, 400, [], b"bad request\n", keep_alive=False)
                return
            if req is None:
                return
            if not await self._serve(host, req, writer):
                return

    def _ours(self, req: _Request) -> bool:
        scheme, _, token = (req.header("authorization") or "").partition(" ")
        return (scheme.lower() == "bearer"
                and hmac.compare_digest(token.strip().encode(), self.placeholder.encode()))

    def _build(self, host: str, req: _Request, token: str | None) -> httpx.Request:
        headers = [(k, v) for k, v in req.headers if k.lower() not in _HOP]
        if token is not None:
            headers = [(k, v) for k, v in headers if k.lower() != "authorization"]
            headers.append(("Authorization", f"Bearer {token}"))
        return self._client.build_request(
            req.method, f"https://{host}{req.target}", headers=headers,
            content=req.body)

    async def _serve(self, host: str, req: _Request, writer) -> bool:
        if not req.target.startswith("/"):
            await _write_full(writer, 400, [], b"absolute-form not supported\n",
                              keep_alive=req.keep_alive)
            return req.keep_alive
        ours = self._ours(req)
        refreshed = swapped = False
        while True:
            lease = self._current["lease"]
            lease_id = lease.get("lease_id") or ""
            token = (lease.get("access_token") or "") if ours else None
            try:
                resp = await self._client.send(self._build(host, req, token), stream=True)
            except httpx.HTTPError as e:
                await _write_full(
                    writer, 502, [("content-type", "text/plain")],
                    f"sp-antigravity proxy: upstream unreachable ({type(e).__name__})\n".encode(),
                    keep_alive=req.keep_alive)
                return req.keep_alive
            if ours:
                self.stats["swapped"] += 1
            if ours and resp.status_code in (401, 429) and not swapped:
                body = await resp.aread()
                await resp.aclose()
                again = await self._recover(resp.status_code, body, lease_id, req,
                                            refreshed=refreshed)
                if again == "refreshed":
                    refreshed = True
                    continue
                if again == "swapped":
                    swapped = True
                    continue
                await _write_full(writer, resp.status_code,
                                  _decoded_headers(resp), body, keep_alive=req.keep_alive)
                return req.keep_alive
            try:
                await _write_stream(writer, resp, head_only=req.method == "HEAD",
                                    keep_alive=req.keep_alive)
            finally:
                await resp.aclose()
            return req.keep_alive

    async def _recover(self, status: int, body: bytes, lease_id: str,
                       req: _Request, *, refreshed: bool) -> str | None:
        """"refreshed" / "swapped" → replay; None → pass the answer through."""
        model = request_model(req.body)
        if status == 401:
            if not refreshed:
                try:
                    await self._refresh(lease_id)
                except Exception as e:  # noqa: BLE001
                    log.info("proxy: token pull failed: %s", e)
                return "refreshed"
            await self._report_once(lease_id, "401",
                                    "upstream rejected the leased Antigravity token (401)")
            return await self._swap(lease_id, "upstream 401", model)
        # 429: let the pool decide from the account's real quota.
        try:
            usable = await self._quota_check(lease_id, model)
        except Exception as e:  # noqa: BLE001
            log.info("proxy: quota check failed: %s", e)
            return None
        if usable:
            return None
        return await self._swap(lease_id, f"upstream 429: {error_message(body)[:80]}", model)

    async def _report_once(self, lease_id: str, code: str, message: str) -> None:
        if not lease_id or (lease_id, code) in self._reported:
            return
        self._reported.add((lease_id, code))
        try:
            await self._report(lease_id, code, message)
        except Exception as e:  # noqa: BLE001
            log.warning("proxy: report-error failed: %s", e)

    async def _swap(self, lease_id: str, reason: str, model: str) -> str | None:
        try:
            await self._swap_from(lease_id, reason, model)
        except Exception as e:  # noqa: BLE001
            log.warning("proxy: swap failed: %s", e)
            return None
        moved = (self._current["lease"].get("lease_id") or "") != lease_id
        return "swapped" if moved else None


def _decoded_headers(resp: httpx.Response) -> list[tuple[str, str]]:
    return [(k, v) for k, v in resp.headers.multi_items()
            if k.lower() not in _HOP and k.lower() != "content-encoding"]


def new_workdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="sp-antigravity-ca-"))


__all__ = [
    "MITM_HOSTS", "MitmProxy", "SessionCA", "UpstreamError", "check_upstream",
    "dial", "intercepts", "new_placeholder", "new_workdir", "probe_upstream",
    "request_model", "upstream_from_env",
]
