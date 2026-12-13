"""http(s) image fetch of the qwen4_moe front ends, behind --image-fetch (OFF by default: the deployed server has no API key and listens on the LAN,
so a fetch is a request the server makes on behalf of any host that can reach it).

Guards, all enforced here (tests/server/test_q4m_vision_fetch.py, against a local stub; nothing goes to the internet in the tests):
  * scheme http / https only; no user:password@ in the URL; no fragment games (urllib's split)
  * the host is resolved ONCE per hop, every returned address must be public (is_global, and not loopback / private / link-local / multicast /
    reserved / unspecified / CGNAT / documentation; IPv4-mapped, 6to4 and NAT64 addresses are judged by the IPv4 address inside; Teredo is refused),
    and the socket connects to the checked address itself, not to the name (no second lookup: DNS rebinding cannot swap the address); TLS still
    verifies the certificate against the original host name (SNI)
  * redirects (301 / 302 / 303 / 307 / 308) are followed by hand, at most `max_redirects`, each hop through the same checks (a redirect to
    127.0.0.1, 10.x, 169.254.169.254, ... is refused before any connection)
  * the response must be 200; Content-Length above the byte limit is refused up front, and the body is read in chunks with the limit enforced on the
    bytes received; one deadline covers resolve + connect + headers + body (default 10 s)
  * no proxy variables are consulted, no cookies, no credentials, `Accept-Encoding: identity`
The module takes `resolver` and `allow` hooks only so that the tests can point it at a loopback stub."""
import http.client
import ipaddress
import socket
import ssl
import threading
import time
from urllib.parse import urljoin, urlsplit

from server.vision_q4m import ImageError


def _check_v4(ip):
    return ip.is_global and not (ip.is_multicast or ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_unspecified)


def is_public_ip(addr):
    """True when `addr` (str or ipaddress object) is a routable public unicast address."""
    ip = ipaddress.ip_address(addr) if not isinstance(addr, (ipaddress.IPv4Address, ipaddress.IPv6Address)) else addr
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            return is_public_ip(ip.ipv4_mapped)
        if ip in ipaddress.ip_network("64:ff9b::/96"):  # NAT64: the IPv4 address is the low 32 bits
            return is_public_ip(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip in ipaddress.ip_network("2002::/16"):  # 6to4: IPv4 in bits 16..48
            return is_public_ip(ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF))
        if ip in ipaddress.ip_network("2001::/32") or ip in ipaddress.ip_network("64:ff9b:1::/48") or ip in ipaddress.ip_network("100::/64"):
            return False  # Teredo, local-use NAT64, discard-only
        return ip.is_global and not (ip.is_multicast or ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_unspecified
                                     or ip.is_site_local)
    return _check_v4(ip)


class Fetcher:
    def __init__(self, max_bytes, timeout=10.0, max_redirects=3, resolver=None, allow=None):
        self.max_bytes = int(max_bytes)
        self.timeout = float(timeout)
        self.max_redirects = int(max_redirects)
        self.resolver = resolver or socket.getaddrinfo
        self.allow = allow or is_public_ip

    def _resolve(self, host, port):
        try:
            infos = self.resolver(host, port, 0, socket.SOCK_STREAM)
        except (socket.gaierror, UnicodeError, OSError) as ex:
            raise ImageError(f"image url: cannot resolve {host!r}: {ex}", code="invalid_image_url")
        ips = []
        for fam, _t, _p, _c, sa in infos:
            if fam in (socket.AF_INET, socket.AF_INET6) and sa[0] not in ips:
                ips.append(sa[0])
        if not ips:
            raise ImageError(f"image url: {host!r} has no address", code="invalid_image_url")
        for a in ips:  # ALL addresses must be public: a name that also points inside is refused as a whole
            try:
                ok = self.allow(a.split("%")[0])
            except ValueError:
                ok = False
            if not ok:
                raise ImageError("image url: the host resolves to a non-public address (loopback, private, link-local, multicast or reserved); refused",
                                 code="invalid_image_url")
        return ips

    def fetch(self, url):
        deadline = time.monotonic() + self.timeout
        for hop in range(self.max_redirects + 1):
            body, redirect = self._hop(url, deadline)
            if redirect is None:
                return body
            url = urljoin(url, redirect)
        raise ImageError(f"image url: more than {self.max_redirects} redirects", code="invalid_image_url")

    def _hop(self, url, deadline):
        try:
            u = urlsplit(url)
            port = u.port
        except ValueError as ex:
            raise ImageError(f"image url is not valid: {ex}", code="invalid_image_url")
        if u.scheme not in ("http", "https"):
            raise ImageError("image url: only http and https URLs are fetched", code="invalid_image_url")
        if not u.hostname or u.username is not None or u.password is not None:
            raise ImageError("image url: a host name is required and user:password@ is not allowed", code="invalid_image_url")
        host = u.hostname
        https = u.scheme == "https"
        port = port or (443 if https else 80)
        ips = self._resolve(host, port)
        last = None
        for ip in ips:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ImageError(f"image url: fetch timed out after {self.timeout:g} s", code="image_fetch_timeout")
            conn = (http.client.HTTPSConnection(host, port, timeout=remaining, context=ssl.create_default_context()) if https
                    else http.client.HTTPConnection(host, port, timeout=remaining))
            # connect to the address that was checked, not to the name; HTTPSConnection still wraps with server_hostname=host
            conn._create_connection = (lambda addr, timeout=None, source_address=None, _ip=ip, _c=socket.create_connection:
                                       _c((_ip, addr[1]), timeout, source_address))
            # review 4 (H19): a hard wall-clock cut-off. A per-recv timeout is reset by every trickled byte (slowloris); closing the socket at the
            # deadline ends a read wherever it hangs (connect excepted: that has its own timeout)
            def _cut(_c=conn):
                try:
                    if _c.sock is not None:
                        _c.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                _c.close()
            watchdog = threading.Timer(remaining, _cut)
            watchdog.daemon = True
            watchdog.start()
            try:
                path = (u.path or "/") + (("?" + u.query) if u.query else "")
                conn.request("GET", path, headers={"Host": u.netloc.rpartition("@")[2], "User-Agent": "dgxi-image-fetch", "Accept": "image/*",
                                                   "Accept-Encoding": "identity", "Connection": "close"})
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location")
                    if not loc:
                        raise ImageError("image url: redirect without a Location", code="invalid_image_url")
                    return None, loc
                if resp.status != 200:
                    raise ImageError(f"image url: the server answered HTTP {resp.status}", code="invalid_image_url")
                cl = resp.getheader("Content-Length")
                if cl and cl.isascii() and cl.isdigit() and len(cl) <= 20 and int(cl) > self.max_bytes:  # review 4 (M5): int('²') / 5000 digits raise ValueError
                    raise ImageError(f"image is larger than the {self.max_bytes} byte limit (--image-max-bytes-mib)", code="image_too_large")
                chunks, n = [], 0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ImageError(f"image url: fetch timed out after {self.timeout:g} s", code="image_fetch_timeout")
                    if conn.sock is not None:
                        conn.sock.settimeout(remaining)
                    c = resp.read1(65536)  # review 4 (H19): read() loops recv() until 64 KiB arrive; read1() returns what one recv gave
                    if not c:
                        break
                    n += len(c)
                    if n > self.max_bytes:
                        raise ImageError(f"image is larger than the {self.max_bytes} byte limit (--image-max-bytes-mib)", code="image_too_large")
                    chunks.append(c)
                return b"".join(chunks), None
            except ImageError:
                raise
            except (socket.timeout, TimeoutError):
                raise ImageError(f"image url: fetch timed out after {self.timeout:g} s", code="image_fetch_timeout")
            except AttributeError:  # the watchdog closed the response under a read (http.client then trips over its own closed fp)
                if time.monotonic() >= deadline:
                    raise ImageError(f"image url: fetch timed out after {self.timeout:g} s", code="image_fetch_timeout")
                raise
            except UnicodeError:  # review 4 (M5): a non-ASCII path / host is encoded by http.client
                raise ImageError("image url: the URL must be ASCII (percent-encode it)", code="invalid_image_url")
            except (OSError, http.client.HTTPException, ssl.SSLError, ValueError) as ex:
                if time.monotonic() >= deadline:  # the watchdog closed the socket
                    raise ImageError(f"image url: fetch timed out after {self.timeout:g} s", code="image_fetch_timeout")
                last = ex  # try the next address of the name
            finally:
                watchdog.cancel()
                conn.close()
        raise ImageError(f"image url: cannot fetch ({type(last).__name__}: {last})", code="invalid_image_url")
