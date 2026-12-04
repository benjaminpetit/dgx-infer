"""PLE n-gram table offload: server flags, the engine options they produce, the default staying resident (and the cache budget
unchanged), and the stats routes. CPU only, no model files and no GPU needed (a stub `_dgxi_q4m` stands in for the engine).
Run: python -m pytest -q tests/server/test_ngram_flags.py   (or tools/server/run_cpu.sh -m pytest -q tests/server)"""
import json
import os
import sys
import time
import types

import pytest
from starlette.testclient import TestClient

from server.app import build_app
from server.config import NGRAM_MODE_ID, ServerConfig, default_cache_gib, ngram_engine_opts, parse_args
from server.engine import SESS_DONE, FakeEngine, FakeHost
from server.engine_q4m import Q4mEngineHost

MODEL = ["--model", "/nonexistent"]


@pytest.fixture
def sidecar(tmp_path):
    p = tmp_path / "ple.sidecar"
    p.write_bytes(b"x" * 16)  # only the existence is checked by the flag parser; the engine reads and validates the header
    return str(p)


def test_default_is_resident_and_unchanged():
    cfg = parse_args(MODEL)
    assert cfg.ngram_table == "resident" and cfg.ngram_sidecar == ""
    assert (cfg.ngram_threads, cfg.ngram_lru_mib, cfg.ngram_early, cfg.ngram_direct) == (128, 128, True, True)
    assert ngram_engine_opts(cfg) == {}  # nothing is added to the engine options: the default engine is exactly what it was
    assert ngram_engine_opts(ServerConfig()) == {}
    assert ServerConfig().ngram_table == "resident"
    assert NGRAM_MODE_ID == {"resident": 0, "shadow": 1, "disk": 2}


@pytest.mark.parametrize("mode", ["shadow", "disk"])
def test_cache_budget_default_does_not_change_with_the_mode(mode, sidecar):
    """Freeing 26 GiB must not silently raise (or lower) the prefix-cache budget: it stays at the max_seq default."""
    for max_seq in (16384, 131072, 262144):
        base = parse_args(MODEL + ["--max-seq", str(max_seq)])
        cfg = parse_args(MODEL + ["--max-seq", str(max_seq), "--ngram-table", mode, "--ngram-sidecar", sidecar])
        assert cfg.cache_gib == base.cache_gib == default_cache_gib(max_seq, cfg.kv_fmt)
        assert cfg.kv_fmt == base.kv_fmt and cfg.max_seq == base.max_seq
    assert parse_args(MODEL + ["--ngram-table", mode, "--ngram-sidecar", sidecar, "--cache-gib", "9"]).cache_gib == 9.0


def test_disk_flags_map_to_engine_opts(sidecar):
    cfg = parse_args(MODEL + ["--ngram-table", "disk", "--ngram-sidecar", sidecar, "--ngram-threads", "32", "--ngram-lru-mib", "256",
                              "--ngram-early", "0", "--ngram-direct", "0", "--ngram-timeout-ms", "5000"])
    assert ngram_engine_opts(cfg) == {"ngram_mode": 2, "ngram_sidecar": sidecar, "ngram_threads": 32, "ngram_lru_mib": 256,
                                      "ngram_early": False, "ngram_direct": False, "ngram_timeout_ms": 5000}
    cfg = parse_args(MODEL + ["--ngram-table", "shadow", "--ngram-sidecar", sidecar])
    o = ngram_engine_opts(cfg)
    assert o["ngram_mode"] == 1 and o["ngram_threads"] == 128 and o["ngram_lru_mib"] == 128 and o["ngram_early"] is True
    assert o["ngram_timeout_ms"] == 30000  # F15: the default of the engine option, settable with --ngram-timeout-ms


def test_sidecar_from_environment(sidecar, monkeypatch):
    monkeypatch.setenv("DGXI_NGRAM_SIDECAR", sidecar)
    assert parse_args(MODEL + ["--ngram-table", "disk"]).ngram_sidecar == sidecar


def test_flag_errors(sidecar, tmp_path):
    def fails(*extra, match):
        with pytest.raises(SystemExit) as e:
            parse_args(MODEL + list(extra))
        assert match in str(e.value)

    fails("--ngram-table", "disk", match="needs --ngram-sidecar")
    fails("--ngram-table", "shadow", match="needs --ngram-sidecar")
    fails("--ngram-table", "disk", "--ngram-sidecar", str(tmp_path / "missing.sidecar"), match="no such file")
    fails("--ngram-table", "disk", "--ngram-sidecar", sidecar, "--ngram-threads", "0", match="--ngram-threads")
    fails("--ngram-table", "disk", "--ngram-sidecar", sidecar, "--ngram-threads", "300", match="--ngram-threads")
    fails("--ngram-table", "disk", "--ngram-sidecar", sidecar, "--ngram-lru-mib", "0", match="--ngram-lru-mib")
    fails("--ngram-table", "disk", "--ngram-sidecar", sidecar, "--ngram-timeout-ms", "10", match="--ngram-timeout-ms")
    with pytest.raises(SystemExit):  # argparse: not a placement
        parse_args(MODEL + ["--ngram-table", "memory"])
    # the sidecar must not live in the model directory (a read-only mount in the container)
    model = tmp_path / "model"
    model.mkdir()
    inside = model / "ple.sidecar"
    inside.write_bytes(b"x")
    with pytest.raises(SystemExit) as e:
        parse_args(["--model", str(model), "--ngram-table", "disk", "--ngram-sidecar", str(inside)])
    assert "inside the model directory" in str(e.value)
    # --fake needs no file; resident ignores the sidecar flags entirely
    assert parse_args(MODEL + ["--fake", "--ngram-table", "disk", "--ngram-sidecar", "/nowhere/x"]).ngram_table == "disk"
    assert parse_args(MODEL + ["--ngram-sidecar", "/nowhere/x"]).ngram_table == "resident"


# ---------------------------------------------------------------- the engine options reach _dgxi_q4m.ServeEngine.load
class _Sess:
    finish_reason = "length"
    error = ""

    def poll(self, ms):
        return [], SESS_DONE

    def cancel(self):
        pass


class _StubEngine:
    def __init__(self, opts, ng):
        self.opts, self.ng, self.budget, self.checked = opts, ng, None, None

    def set_cache_budget(self, g):
        self.budget = g

    def start(self, *a, **k):
        return _Sess()

    def cache_clear(self):
        pass

    def check_memory(self, g):
        self.checked = g

    def mem_info(self):
        return {"free": 9 << 30, "mem_available": 8 << 30, "ple_resident_bytes": 0, "ple_host_bytes": 128 << 20,
                "ple_pinned_bytes": 30 << 20}

    def depth(self):
        return 0

    def cache_stats(self):
        return {"entries": 0, "hits": 0}

    def ngram_stats(self):
        return self.ng

    def shutdown(self):
        pass


def _install_stub(monkeypatch, ng):
    seen = {}
    mod = types.ModuleType("_dgxi_q4m")
    mod.RECOMMENDED_OPTS = {"fast_decode": True, "load_mtp": True, "spec_conf": 0.4}

    class ServeEngine:
        @staticmethod
        def load(model, opts):
            seen["model"], seen["opts"] = model, dict(opts)
            e = _StubEngine(dict(opts), ng)
            seen["engine"] = e
            return e

    mod.ServeEngine = ServeEngine
    monkeypatch.setitem(sys.modules, "_dgxi_q4m", mod)
    return seen


def _wait_ready(host):
    for _ in range(200):
        if host.ready or host.error:
            break
        time.sleep(0.02)
    assert host.ready, host.error


def test_engine_opts_resident_are_untouched(monkeypatch):
    seen = _install_stub(monkeypatch, {"mode": 0})
    host = Q4mEngineHost(parse_args(MODEL + ["--max-seq", "4096", "--cache-gib", "3"]))
    _wait_ready(host)
    o = dict(seen["opts"])
    assert not any(k.startswith("ngram_") for k in o)  # nothing about the n-gram table is added for the default
    o.pop("draft_order", None), o.pop("draft_vocab", None)  # the speed-hunt draft vocabulary the host adds (server/draft_order_q4m.bin)
    assert o == {"fast_decode": True, "load_mtp": True, "spec_conf": 0.4, "max_seq": 4096}
    assert seen["engine"].budget == 3.0 and seen["engine"].checked == 3.0  # the given budget, unchanged
    assert host.cache_stats() == {"entries": 0, "hits": 0}  # no "ngram" key for the default
    assert host.ngram_stats() == {"mode": 0}
    host.shutdown()


def test_engine_opts_disk(monkeypatch, sidecar):
    ng = {"mode": 2, "mode_name": "disk", "store": {"hit_rate": 0.5, "reads": 10}}
    seen = _install_stub(monkeypatch, ng)
    cfg = parse_args(MODEL + ["--max-seq", "131072", "--ngram-table", "disk", "--ngram-sidecar", sidecar, "--ngram-lru-mib", "64", "--cache-gib", "2"])
    host = Q4mEngineHost(cfg)
    _wait_ready(host)
    o = seen["opts"]
    assert o["ngram_mode"] == 2 and o["ngram_sidecar"] == sidecar and o["ngram_lru_mib"] == 64 and o["ngram_threads"] == 128
    assert o["max_seq"] == 131072 and o["fast_decode"] is True
    assert seen["engine"].budget == 2.0 and seen["engine"].checked == 2.0  # the cache budget did not move
    st = host.cache_stats()
    assert st["ngram"] == ng and st["entries"] == 0
    assert host.ngram_stats() == ng
    host.shutdown()


def test_user_opts_can_still_override(monkeypatch, sidecar):
    seen = _install_stub(monkeypatch, {"mode": 1})
    cfg = parse_args(MODEL + ["--ngram-table", "shadow", "--ngram-sidecar", sidecar, "--cache-gib", "2", "--opts", json.dumps({"ngram_threads": 64})])
    host = Q4mEngineHost(cfg)
    _wait_ready(host)
    assert seen["opts"]["ngram_mode"] == 1 and seen["opts"]["ngram_threads"] == 64
    host.shutdown()


# ---------------------------------------------------------------- routes
class _CacheEngine(FakeEngine):
    def cache_stats(self):
        return {"entries": 1}


def _client(cfg, engine):
    app = build_app(cfg, host=FakeHost(cfg, None, engine), tok=object(), template=object())
    return TestClient(app)


def test_ngram_route_resident():
    with _client(ServerConfig(), FakeEngine()) as c:
        r = c.get("/dgxi/ngram")
        assert r.status_code == 200 and r.json() == {"mode": 0, "mode_name": "resident"}
        assert c.get("/dgxi/cache").json() == {}  # a fake engine without cache stats: unchanged


def test_ngram_route_disk():
    eng = _CacheEngine()
    eng.ngram = {"mode": 2, "mode_name": "disk", "store": {"hit_rate": 0.62, "reads": 100, "err_crc": 0}, "stage_ms": 1.5}
    with _client(ServerConfig(ngram_table="disk"), eng) as c:
        assert c.get("/dgxi/ngram").json() == eng.ngram
        d = c.get("/dgxi/cache").json()
        assert d["entries"] == 1 and d["ngram"] == eng.ngram
    eng2 = _CacheEngine()  # resident: /dgxi/cache is exactly what it was
    with _client(ServerConfig(), eng2) as c:
        assert c.get("/dgxi/cache").json() == {"entries": 1}


def test_ngram_route_needs_the_key():
    eng = FakeEngine()
    with _client(ServerConfig(api_key="secret"), eng) as c:
        assert c.get("/dgxi/ngram").status_code == 401
        assert c.get("/dgxi/ngram", headers={"x-api-key": "secret"}).status_code == 200
