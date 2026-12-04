"""7.4.1 conformance: the official openai / anthropic SDKs against a server.

  live:  DGXI_BASE_URL=http://127.0.0.1:8000 tools/server/run_cpu.sh -m pytest -q tests/conformance
  fake:  tools/server/run_cpu.sh -m pytest -q tests/conformance      (in-process FakeEngine server on a free port)

Against the live server the model decides the output, so prompts are written to be unambiguous (temperature 0, thinking
off where the test is about something else). Against the fake server each test scripts the engine output with
`env.script(...)` (a no-op when live). Tests that need one mode only skip in the other.
DGXI_API_KEY: the key of a live server that has one (the 401 test runs only then)."""
import os
import socket
import threading
import time

import anthropic
import openai
import pytest

MODEL = os.environ.get("DGXI_MODEL", "/model")
SERVED_NAME = os.environ.get("DGXI_SERVED_NAME", "Qwen4-35B-A3B")  # the name /v1/models lists


class Env:
    def __init__(self, base, live, engine=None, cfg=None, tok=None, key=""):
        self.base, self.live, self.engine, self.cfg, self.tok, self.key = base, live, engine, cfg, tok, key

    def script(self, text, eos=True):
        """Fake mode: the engine replays `text` (plus EOS). Live: no-op."""
        if self.live:
            return
        self.engine.script = self.tok.encode(text) + ([self.cfg.eos_ids[0]] if eos else [])
        self.engine.finish_error = None

    def oai(self, **kw):
        return openai.OpenAI(base_url=self.base + "/v1", api_key=kw.pop("api_key", self.key or "none"), max_retries=0,
                             timeout=kw.pop("timeout", 600), **kw)

    def ant(self, **kw):
        return anthropic.Anthropic(base_url=self.base, api_key=kw.pop("api_key", self.key or "none"), max_retries=0,
                                   timeout=kw.pop("timeout", 600), **kw)


def _fake_env():
    import uvicorn

    from server.app import build_app
    from server.config import ServerConfig, load_model_defaults
    from server.engine import FakeHost
    from server.model_select import make_fake_engine, make_template, make_tok

    tok = make_tok(MODEL)
    template = make_template(MODEL, tok)
    cfg = load_model_defaults(ServerConfig(model=MODEL, max_seq=4096, served_name=SERVED_NAME))
    eng = make_fake_engine(MODEL)
    app = build_app(cfg, host=FakeHost(cfg, template, eng), tok=tok, template=template)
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
    return Env(f"http://127.0.0.1:{port}", False, eng, cfg, tok), uv, th


@pytest.fixture(scope="session")
def env():
    base = os.environ.get("DGXI_BASE_URL")
    if base:
        yield Env(base.rstrip("/").removesuffix("/v1"), True, key=os.environ.get("DGXI_API_KEY", ""))
        return
    e, uv, th = _fake_env()
    yield e
    uv.should_exit = True
    th.join(5)


@pytest.fixture
def E(env):
    if not env.live:
        env.cfg.api_key = ""
        env.cfg.max_queue = 16
        env.engine.hold = None
        env.engine.prefill_s = 0.0
        env.script("Let me think.\n</think>\n\nHello there!")
    return env


def max_seq(env):
    """The server's context length: /v1/models max_model_len (live), the config (fake)."""
    if not env.live:
        return env.cfg.max_seq
    import json
    import urllib.request
    req = urllib.request.Request(env.base + "/v1/models", headers={"authorization": f"Bearer {env.key}"} if env.key else {})  # H1/D9
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(json.load(r)["data"][0]["max_model_len"])


def live_only(env):
    if not env.live:
        pytest.skip("needs the real model")


def fake_only(env):
    if env.live:
        pytest.skip("needs the FakeEngine")
