"""Q6: model setup by config.json `model_type` (server/model_select.py, docs/qwen4_plan.md 5.4): qwen4_moe loads _dgxi_q4m with its own
tokenizer / template / parsers; a real server refuses any other model type. CPU only; stub engine modules, no GPU."""
import json
import os
import sys
import types

import pytest

import test_ngram_flags as ng
from server import model_select
from server.config import parse_args
from server.engine_q4m import Q4M_VOCAB, Q4mEngineHost, Q4mFakeEngine

MODEL = os.environ.get("DGXI_MODEL", "/model")


def mkdir(tmp_path, mtype, name="m"):
    d = tmp_path / name
    d.mkdir()
    cfg = {"model_type": mtype} if mtype else {}
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044], "temperature": 1.0, "top_k": 20}))
    return str(d)


def test_model_type_and_dispatch_names(tmp_path):
    q = mkdir(tmp_path, "qwen4_moe", "q")
    e = mkdir(tmp_path, "llama", "e")
    assert model_select.model_type(q) == "qwen4_moe" and model_select.model_type(e) == "llama"
    assert model_select.model_type(str(tmp_path / "nowhere")) is None
    assert model_select.model_type(mkdir(tmp_path, None, "n")) is None
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "config.json").write_text("{not json")
    assert model_select.model_type(str(tmp_path / "bad")) is None
    assert model_select.is_q4m(q) and not model_select.is_q4m(e) and not model_select.is_q4m("/nonexistent")


def test_other_model_types_are_refused(tmp_path):
    """Only qwen4_moe is served: a real server (not --fake) refuses any other model_type, or none."""
    for mtype, name in (("llama", "e"), (None, "n")):
        d = mkdir(tmp_path, mtype, name)
        with pytest.raises(SystemExit, match="serves only qwen4_moe"):
            model_select.make_engine_host(parse_args(["--model", d]), None)
        assert parse_args(["--model", d, "--fake"]).fake  # the CPU fake server has no engine to protect


def test_q4m_uses_the_q4m_classes(q4m_dir):
    from server.template_q4m import ChatTemplate4
    from server.tokenizer_q4m import Tok4
    from server.toolparse_q4m import Qwen4ReasoningSplitter, Qwen4ToolCallParser
    tok = model_select.make_tok(q4m_dir)
    assert type(tok) is Tok4 and tok.tool_parser_cls is Qwen4ToolCallParser and tok.splitter_cls is Qwen4ReasoningSplitter
    assert type(model_select.make_template(q4m_dir, tok)) is ChatTemplate4
    assert type(model_select.make_fake_engine(q4m_dir)) is Q4mFakeEngine


def test_config_defaults_per_model(tmp_path):
    q = mkdir(tmp_path, "qwen4_moe", "q")
    c = parse_args(["--model", q])
    assert c.served_name == "Qwen4-35B-A3B" and c.eos_ids == [248046, 248044] and c.max_seq == 131072
    assert parse_args(["--model", q, "--served-name", "mine"]).served_name == "mine"
    assert parse_args(["--model", q, "--max-seq", "262144", "--kv-fmt", "bf16"]).kv_fmt == 0
    # PLE table placement (the engine validates the sidecar); the flag needs a sidecar
    assert parse_args(["--model", q, "--fake", "--ngram-table", "disk", "--ngram-sidecar", "/x"]).ngram_table == "disk"
    with pytest.raises(SystemExit, match="needs --ngram-sidecar"):
        parse_args(["--model", q, "--fake", "--ngram-table", "disk"])


class _Q4mStubEngine(ng._StubEngine):
    """ServeEngine of _dgxi_q4m (Q8): the budget without --cache-gib comes from auto_cache_budget() (GiB), after the warm-up."""

    def auto_cache_budget(self):
        return 12.5


def _stub_module(monkeypatch, name, seen):
    mod = types.ModuleType(name)
    mod.RECOMMENDED_OPTS = {"marker": name}

    class Engine:
        @staticmethod
        def load(model, opts):
            seen.append((name, model, dict(opts)))
            if name == "_dgxi_q4m":
                return _Q4mStubEngine(dict(opts), {"mode": 0})
            return ng._StubEngine(dict(opts), {"mode": 0})

    if name == "_dgxi_q4m":
        mod.ServeEngine = Engine  # Q7: the serving class of _dgxi_q4m (its `Engine` is the reference engine without a load())
    else:
        mod.Engine = Engine
    monkeypatch.setitem(sys.modules, name, mod)


def test_engine_host_imports_the_right_module(monkeypatch, tmp_path):
    seen = []
    _stub_module(monkeypatch, "_dgxi_q4m", seen)
    q = mkdir(tmp_path, "qwen4_moe", "q")
    with pytest.raises(SystemExit, match="FP8 K / V"):  # review 2 (M4): FP8 K / V is refused for qwen4_moe (the cache's page copies use the bf16 stride)
        parse_args(["--model", q, "--max-seq", "4096", "--kv-fmt", "fp8"])
    with pytest.raises(SystemExit, match="FP8 K / V"):  # `auto` above 131072 picks FP8: the launcher always passes bf16, a bare `python -m server` is refused
        parse_args(["--model", q, "--max-seq", "262144"])
    h = model_select.make_engine_host(parse_args(["--model", q, "--max-seq", "4096"]), None)
    assert type(h) is Q4mEngineHost
    ng._wait_ready(h)
    seen[0][2].pop("draft_order", None), seen[0][2].pop("draft_vocab", None)  # the speed-hunt draft vocabulary the host adds (server/draft_order_q4m.bin)
    assert seen == [("_dgxi_q4m", q, {"marker": "_dgxi_q4m", "max_seq": 4096})]
    assert h.eng.budget == 12.5 and h.eng.checked == 12.5  # Q8: no --cache-gib: the budget is derived from the free memory
    assert h.cfg.cache_gib == 12.5
    h.shutdown()
    seen.clear()
    h = model_select.make_engine_host(parse_args(["--model", q, "--max-seq", "4096", "--cache-gib", "3"]), None)
    ng._wait_ready(h)
    assert h.eng.budget == 3.0 and h.eng.checked == 3.0  # an explicit --cache-gib is taken as given
    h.shutdown()
    seen.clear()
    h = model_select.make_engine_host(parse_args(["--model", q, "--max-seq", "4096", "--no-cache"]), None)
    ng._wait_ready(h)
    assert h.eng.budget == 0.0
    h.shutdown()


def test_q4m_host_reports_a_missing_module(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "_dgxi_q4m", None)  # import raises ImportError
    q = mkdir(tmp_path, "qwen4_moe", "q")
    h = Q4mEngineHost(parse_args(["--model", q]))
    for _ in range(200):
        if h.error:
            break
        import time
        time.sleep(0.02)
    assert h.error and "_dgxi_q4m" in h.error and not h.ready
    h.shutdown()


def test_q4m_host_user_opts_override(monkeypatch, tmp_path):
    seen = []
    _stub_module(monkeypatch, "_dgxi_q4m", seen)
    q = mkdir(tmp_path, "qwen4_moe", "q")
    h = Q4mEngineHost(parse_args(["--model", q, "--max-seq", "4096", "--opts", json.dumps({"marker": "mine", "x": 1})]))
    ng._wait_ready(h)
    seen[0][2].pop("draft_order", None), seen[0][2].pop("draft_vocab", None)  # added by the host (server/draft_order_q4m.bin)
    assert seen[0][2] == {"marker": "mine", "max_seq": 4096, "x": 1}
    h.shutdown()


def test_fake_engine_q4m_checks_vocab():
    e = Q4mFakeEngine([1, 2, 3])
    s = e.start([5, Q4M_VOCAB - 1], 3, [])
    assert s.poll(500)
    for bad in ([Q4M_VOCAB], [-1], [1, 2, 10**9]):
        with pytest.raises(RuntimeError, match="out of range"):
            e.start(bad, 3, [])
    with pytest.raises(RuntimeError, match="empty prompt"):
        e.start([], 3, [])


def test_fake_app(q4m_dir):
    """build_app(--fake) wires the model's own tokenizer, template, parsers and fake engine, and answers a chat request."""
    from starlette.testclient import TestClient
    from server.app import build_app
    from server.engine import FakeHost
    cfg = parse_args(["--model", q4m_dir, "--fake", "--max-seq", "4096"])
    app = build_app(cfg)
    assert isinstance(app.state.host, FakeHost) and type(app.state.host.eng) is Q4mFakeEngine
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200, r.text
        m = r.json()["choices"][0]["message"]
        assert m["reasoning_content"] == "Thinking about it." and m["content"] == "Hello from the fake engine."
        assert c.get("/v1/models").json()["data"][0]["id"] == "Qwen4-35B-A3B"
