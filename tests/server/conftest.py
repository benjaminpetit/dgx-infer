"""FakeEngine fixtures: a real uvicorn server on a free port (so client disconnects are real), the real tokenizer and template.
Run: tools/eval/layer_diff/run.sh pycpu -m pytest -q tests/server"""
import http.client
import json
import os
import socket
import threading
import time

import pytest
import uvicorn

from server.app import build_app
from server.config import ServerConfig, load_model_defaults
from server.engine import FakeHost
from server.model_select import make_fake_engine, make_template, make_tok

MODEL = os.environ.get("DGXI_MODEL", "/model")


@pytest.fixture(scope="session")
def tok():
    return make_tok(MODEL)  # model_type of $DGXI_MODEL's config.json picks the model's tokenizer / template


@pytest.fixture(scope="session")
def template(tok):
    return make_template(MODEL, tok)


class Srv:
    def __init__(self, port, engine, cfg, tok):
        self.port, self.engine, self.cfg, self.tok = port, engine, cfg, tok

    def script(self, text, eos=True):
        self.engine.script = self.tok.encode(text) + ([self.cfg.eos_ids[0]] if eos else [])
        self.engine.finish_error = None

    def conn(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)

    def post(self, path, body, headers=None):
        c = self.conn()
        c.request("POST", path, json.dumps(body), {"content-type": "application/json", **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data.decode()

    def get(self, path):
        c = self.conn()
        c.request("GET", path)
        r = c.getresponse()
        data = json.loads(r.read())
        c.close()
        return r.status, data

    def sse(self, path, body, headers=None):
        """-> (status, list of (event name or None, parsed data))."""
        c = self.conn()
        c.request("POST", path, json.dumps(body), {"content-type": "application/json", **(headers or {})})
        r = c.getresponse()
        raw = r.read().decode()
        c.close()
        out = []
        for block in raw.split("\n\n"):
            if not block.strip() or block.startswith(":"):
                continue
            name, data = None, None
            for line in block.split("\n"):
                if line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    data = line[6:]
            out.append((name, data if data == "[DONE]" else json.loads(data)))
        return r.status, out


@pytest.fixture(scope="session")
def server(tok, template):
    cfg = load_model_defaults(ServerConfig(model=MODEL, max_seq=4096, served_name="test-model"))
    eng = make_fake_engine(MODEL)
    host = FakeHost(cfg, template, eng)
    app = build_app(cfg, host=host, tok=tok, template=template)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=uv.run, daemon=True)
    th.start()
    for _ in range(200):
        if uv.started:
            break
        time.sleep(0.05)
    assert uv.started, "the test server did not start"  # H1/D9
    srv = Srv(port, eng, cfg, tok)
    srv.host = host
    yield srv
    uv.should_exit = True
    th.join(5)


@pytest.fixture
def srv(server):
    server.cfg.api_key = ""
    server.cfg.max_body_bytes = 32 << 20
    server.host.ready, server.host.error = True, None
    server.engine.hold = None
    server.engine.prefill_s = 0.0
    server.script("Let me think.\n</think>\n\nHello there!")
    return server


# ---- qwen4_moe (phase Q6): the q4m tests run against $DGXI_MODEL when that is a qwen4_moe directory, else $DGXI_Q4M_MODEL
# (the tokenizer / template / parity tests need only tokenizer-compat and tiktoken.model); the HTTP tests need DGXI_MODEL itself
def _q4m_dir():
    from server.model_select import is_q4m
    for d in (MODEL, os.environ.get("DGXI_Q4M_MODEL", "")):
        if d and is_q4m(d):
            return d
    return None


@pytest.fixture(scope="session")
def q4m_dir():
    d = _q4m_dir()
    if d is None:
        pytest.skip("no qwen4_moe model directory (DGXI_MODEL or DGXI_Q4M_MODEL)")
    return d


@pytest.fixture(scope="session")
def q4_tok(q4m_dir):
    from server.tokenizer_q4m import Tok4
    return Tok4(q4m_dir)


@pytest.fixture(scope="session")
def q4_tpl(q4m_dir, q4_tok):
    from server.template_q4m import ChatTemplate4
    return ChatTemplate4(q4m_dir, q4_tok)


@pytest.fixture(scope="session")
def q4_ref(q4m_dir):
    """The reference tokenizer (tiktoken, the checkpoint's own rules) and encoder module."""
    pytest.importorskip("tiktoken")
    if not os.path.exists(os.path.join(q4m_dir, "tiktoken.model")):
        pytest.skip("no tiktoken.model")
    import q4m_ref
    return q4m_ref.RefTokenizer(q4m_dir), q4m_ref.load_ref_encoder_module()


@pytest.fixture
def q4(srv):
    """The HTTP server fixture, only when it serves a qwen4_moe directory."""
    from server.model_select import is_q4m
    if not is_q4m(MODEL):
        pytest.skip("the server under test is not a qwen4_moe model (DGXI_MODEL)")
    return srv
