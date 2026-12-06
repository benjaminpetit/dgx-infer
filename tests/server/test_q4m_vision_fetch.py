"""Remote image URLs of qwen4_moe (server/fetch_q4m.py): the SSRF guard, the limits, and the off-by-default flag. Everything runs against a stub HTTP server on
127.0.0.1 inside the test process; nothing is ever fetched from the internet (the guard refuses loopback, so the stub is only reachable through the
`allow` hook the tests pass, and the resolver is a fake)."""
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from server.fetch_q4m import Fetcher, is_public_ip
from server.vision_q4m import ImageError


class Stub:
    """A local HTTP server; `hits` records (path, Host header) of every request that arrived."""

    def __init__(self):
        self.hits = []
        self.routes = {}
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                stub.hits.append((self.path, self.headers.get("Host")))
                r = stub.routes.get(self.path.split("?")[0])
                if r is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                r(self)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def body(self, path, data, ctype="image/png"):
        def h(req):
            req.send_response(200)
            req.send_header("Content-Type", ctype)
            req.send_header("Content-Length", str(len(data)))
            req.end_headers()
            req.wfile.write(data)
        self.routes[path] = h

    def redirect(self, path, to, code=302):
        def h(req):
            req.send_response(code)
            req.send_header("Location", to)
            req.send_header("Content-Length", "0")
            req.end_headers()
        self.routes[path] = h

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def loop_ok(ip):  # TEST HOOK: the stub lives on loopback; everything else keeps the real rule
    return ip == "127.0.0.1" or is_public_ip(ip)


def fetcher(**kw):
    kw.setdefault("max_bytes", 1 << 20)
    kw.setdefault("timeout", 5.0)
    return Fetcher(**kw)


@pytest.mark.parametrize("ip,public", [
    ("8.8.8.8", True), ("1.1.1.1", True), ("93.184.216.34", True), ("2606:4700:4700::1111", True),
    ("127.0.0.1", False), ("127.1.2.3", False), ("::1", False), ("10.0.0.5", False), ("172.16.0.1", False), ("172.31.255.255", False), ("192.168.1.1", False),
    ("169.254.169.254", False), ("100.64.0.1", False), ("0.0.0.0", False), ("224.0.0.1", False), ("239.255.255.250", False), ("240.0.0.1", False),
    ("255.255.255.255", False), ("192.0.2.1", False), ("198.51.100.7", False), ("203.0.113.9", False), ("198.18.0.1", False),
    ("fe80::1", False), ("fc00::1", False), ("fd12:3456::1", False), ("ff02::1", False), ("::", False), ("::ffff:127.0.0.1", False),
    ("::ffff:10.1.2.3", False), ("::ffff:8.8.8.8", True), ("64:ff9b::7f00:1", False), ("64:ff9b::808:808", True), ("2002:7f00:1::", False), ("2002:0808:0808::", True),
    ("2001:0:4136:e378:8000:63bf:3fff:fdd2", False), ("fec0::1", False),
])
def test_is_public_ip(ip, public):
    assert is_public_ip(ip) is public


def test_loopback_stub_is_refused_without_the_hook_and_never_contacted(stub):
    stub.body("/a.png", b"x")
    with pytest.raises(ImageError, match="non-public address") as ei:
        fetcher().fetch(f"http://127.0.0.1:{stub.port}/a.png")
    assert ei.value.status == 400
    assert stub.hits == []                       # refused before any connection
    with pytest.raises(ImageError, match="non-public address"):
        fetcher().fetch(f"http://localhost:{stub.port}/a.png")  # a name that resolves to loopback
    assert stub.hits == []
    for url in ("http://[::1]/", "http://10.0.0.1/", "http://169.254.169.254/latest/meta-data/", "http://192.168.0.1:8080/x", "http://0.0.0.0/",
                "http://[::ffff:127.0.0.1]/", "http://2130706433/", "http://0x7f.1/"):  # decimal / hex spellings of loopback
        with pytest.raises(ImageError):
            fetcher().fetch(url)


def test_fetch_ok_and_connects_to_the_checked_address(stub):
    data = b"\x89PNG-ish bytes" * 10
    stub.body("/img.png", data)
    calls = []

    def resolver(host, port, family=0, type=0):
        calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    f = fetcher(resolver=resolver, allow=loop_ok)
    assert f.fetch(f"http://pinned.test:{stub.port}/img.png?x=1") == data
    assert calls == ["pinned.test"]              # resolved once; the connection went to the checked IP, not to a second lookup
    assert stub.hits == [("/img.png?x=1", f"pinned.test:{stub.port}")]  # the Host header is the original name


def test_dns_answer_with_one_private_address_is_refused(stub):
    stub.body("/img.png", b"x")

    def resolver(host, port, family=0, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)), (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.1.1", port))]

    with pytest.raises(ImageError, match="non-public"):
        fetcher(resolver=resolver).fetch(f"http://mixed.test:{stub.port}/img.png")
    assert stub.hits == []

    def nxdomain(host, port, family=0, type=0):
        raise socket.gaierror(-2, "Name or service not known")

    with pytest.raises(ImageError, match="cannot resolve"):
        fetcher(resolver=nxdomain).fetch("http://nothing.invalid/x.png")


def test_redirects_are_rechecked(stub):
    stub.body("/final.png", b"PNGDATA")
    stub.redirect("/ok", f"http://127.0.0.1:{stub.port}/final.png")
    stub.redirect("/to_private", "http://10.0.0.1/secret", 301)
    stub.redirect("/to_meta", "http://169.254.169.254/latest/meta-data/", 307)
    stub.redirect("/to_loop6", "http://[::1]:1/", 308)
    stub.redirect("/loop", f"http://127.0.0.1:{stub.port}/loop")
    stub.redirect("/ftp", "ftp://example.com/x", 302)
    f = fetcher(allow=loop_ok)
    assert f.fetch(f"http://127.0.0.1:{stub.port}/ok") == b"PNGDATA"
    for p in ("/to_private", "/to_meta", "/to_loop6", "/ftp"):
        with pytest.raises(ImageError):
            f.fetch(f"http://127.0.0.1:{stub.port}{p}")
    with pytest.raises(ImageError, match="more than 3 redirects"):
        f.fetch(f"http://127.0.0.1:{stub.port}/loop")
    assert len([h for h in stub.hits if h[0] == "/loop"]) == 4
    # a redirect to a name that resolves to loopback is refused by the real rule (the hook above accepts only the literal 127.0.0.1 and public addresses)
    stub.redirect("/to_name", f"http://localhost:{stub.port}/final.png")
    with pytest.raises(ImageError, match="non-public"):
        fetcher().fetch(f"http://127.0.0.1:{stub.port}/to_name")


def test_url_shape_is_validated():
    f = fetcher()
    for url, why in [("ftp://example.com/a.png", "http and https"), ("file:///etc/passwd", "http and https"), ("gopher://example.com/", "http and https"),
                     ("http://user:pass@example.com/a.png", "user:password"), ("http:///nohost", "host name"), ("http://example.com:99999/", "not valid"),
                     ("//example.com/a.png", "http and https"), ("example.com/a.png", "http and https")]:
        with pytest.raises(ImageError, match=why):
            f.fetch(url)


def test_size_limit_content_length_and_streamed(stub):
    stub.body("/big.bin", b"a" * 5000)
    f = fetcher(max_bytes=1000, allow=loop_ok)
    with pytest.raises(ImageError, match="1000 byte limit"):
        f.fetch(f"http://127.0.0.1:{stub.port}/big.bin")

    def chunked(req):  # no Content-Length: the limit is enforced on the bytes received
        req.send_response(200)
        req.send_header("Transfer-Encoding", "chunked")
        req.end_headers()
        for _ in range(20):
            req.wfile.write(b"%x\r\n" % 500 + b"b" * 500 + b"\r\n")
        req.wfile.write(b"0\r\n\r\n")

    stub.routes["/chunked"] = chunked
    with pytest.raises(ImageError, match="1000 byte limit"):
        f.fetch(f"http://127.0.0.1:{stub.port}/chunked")
    stub.body("/small.bin", b"c" * 1000)
    assert fetcher(max_bytes=1000, allow=loop_ok).fetch(f"http://127.0.0.1:{stub.port}/small.bin") == b"c" * 1000


def test_timeout(stub):
    def slow(req):
        req.send_response(200)
        req.send_header("Content-Length", "10")
        req.end_headers()
        req.wfile.write(b"12345")
        req.wfile.flush()
        time.sleep(3)
        req.wfile.write(b"67890")

    def stall(req):
        time.sleep(3)

    stub.routes["/slow"] = slow
    stub.routes["/stall"] = stall
    f = fetcher(timeout=0.6, allow=loop_ok)
    for p in ("/slow", "/stall"):
        t = time.monotonic()
        with pytest.raises(ImageError, match="timed out"):
            f.fetch(f"http://127.0.0.1:{stub.port}{p}")
        assert time.monotonic() - t < 2.5


def test_non_200_and_connection_errors(stub):
    f = fetcher(allow=loop_ok)
    with pytest.raises(ImageError, match="HTTP 404"):
        f.fetch(f"http://127.0.0.1:{stub.port}/missing.png")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here now
    with pytest.raises(ImageError, match="cannot fetch"):
        f.fetch(f"http://127.0.0.1:{port}/x")


# ---- the service: off by default, and on with the flag
def test_service_fetch_is_off_by_default_and_says_how_to_enable_it(q4m_dir):
    pytest.importorskip("PIL")
    from server.vision_q4m import VisionLimits, VisionService
    svc = VisionService(q4m_dir)
    assert svc.limits.fetch is False
    with pytest.raises(ImageError) as ei:
        svc.load_source("data", "https://example.com/cat.png")
    assert "--image-fetch" in str(ei.value) and "data:" in str(ei.value) and ei.value.status == 400 and ei.value.code == "image_url_fetch_disabled"
    with pytest.raises(ImageError, match="--image-fetch"):
        svc.load_source("url", "http://127.0.0.1/x")
    # on: goes through the guard (loopback refused even then)
    on = VisionService(q4m_dir, VisionLimits(fetch=True))
    with pytest.raises(ImageError, match="non-public"):
        on.load_source("data", "http://127.0.0.1:9/x.png")
    import io

    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(b, "PNG")
    st = Stub()
    try:
        st.body("/p.png", b.getvalue())
        svc2 = VisionService(q4m_dir, VisionLimits(fetch=True), fetcher=fetcher(allow=loop_ok))
        assert svc2.load_source("data", f"http://127.0.0.1:{st.port}/p.png") == b.getvalue()
    finally:
        st.close()
