"""Review 2 (docs/qwen4_review2.md, docs/qwen4_q10_review.md) fixes on the Python side: one warm-up, clamped to small contexts; the launcher; FP8 refused;
the fatal watcher is joined at shutdown."""
import sys
import threading

import pytest

import test_ngram_flags as ng
from server import launch_q4m
from server.engine_q4m import Q4mEngineHost
from test_q4m_review_fixes import _Stub, mkdir


def test_one_warmup_method():
    """M1: the class body defines _warmup exactly once (the second definition used to replace the first)."""
    import ast
    import inspect

    import server.engine_q4m as m
    tree = ast.parse(inspect.getsource(m))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Q4mEngineHost")
    names = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
    assert names.count("_warmup") == 1


def _host_ms(monkeypatch, tmp_path, ms, slots=1):
    import types
    holder = {}
    mod = types.ModuleType("_dgxi_q4m")
    mod.RECOMMENDED_OPTS = {}

    class Stub2(_Stub):
        def n_slots(self):
            return slots

        def slot_info(self):
            return [{"cap": ms, "busy": False, "rows": 0}] * slots

    class SE:
        @staticmethod
        def load(model, opts):
            holder["eng"] = Stub2(dict(opts), {"mode": 0})
            return holder["eng"]

    mod.ServeEngine = SE
    monkeypatch.setitem(sys.modules, "_dgxi_q4m", mod)
    from server.config import parse_args
    cfg = parse_args(["--model", mkdir(tmp_path), "--max-seq", str(ms)])
    h = Q4mEngineHost(cfg, None)
    ng._wait_ready(h)
    return h, holder["eng"]


@pytest.mark.parametrize("ms,slots", [(256, 1), (1024, 4), (4300, 4)])
def test_warmup_fits_small_contexts(monkeypatch, tmp_path, ms, slots):
    """q10 H1: a --max-seq of a few hundred rows used to crash the warm-up (4,200-row junk prompt, 300-token slot prompts)."""
    h, eng = _host_ms(monkeypatch, tmp_path, ms, slots)
    try:
        assert h.ready, h.error
    finally:
        h.shutdown()


def test_launcher_defaults(monkeypatch, tmp_path):
    """q10 H3: `--model` defaulting to /model must not skip the bf16 default; an explicit argv is what the server parses."""
    assert launch_q4m._model_arg([]) == "/model"
    assert launch_q4m._model_arg(["--model", "x"]) == "x"
    assert launch_q4m._model_arg(["--model=y"]) == "y"
    seen = {}
    import server.__main__ as sm
    monkeypatch.setattr(sm, "main", lambda: seen.setdefault("argv", list(sys.argv)))
    q = mkdir(tmp_path)
    launch_q4m.main(["--model", q, "--max-seq", "262144"])
    assert seen["argv"][1:] == ["--model", q, "--max-seq", "262144", "--kv-fmt", "bf16"]
    seen.clear()
    launch_q4m.main(["--model", q, "--kv-fmt", "bf16", "--port", "9"])
    assert seen["argv"][1:] == ["--model", q, "--kv-fmt", "bf16", "--port", "9"]


def test_shutdown_joins_the_fatal_watcher(monkeypatch, tmp_path):
    h, eng = _host_ms(monkeypatch, tmp_path, 4096)
    th = h._watch_th
    assert th is not None and th.is_alive()
    h.shutdown()
    assert not th.is_alive()
