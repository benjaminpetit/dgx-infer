"""Qwen4 PLE n-gram offload CPU tests as a pytest entry: the hash fixture matches the pure-Python port of the vLLM kernel, and the C++ unit tests (sidecar
format with page / row CRCs, builder round trip / resume / refusals / free-space guard, RowStore: corrupt page, wrong slot, moved page, short read, EIO,
missing / truncated file, identity, LRU eviction, concurrency, timeout, bounded shutdown, host hash) build and pass. Needs a C++20 compiler; no GPU.
Run: python -m pytest -q tests/ngram_q4m     (or tools/ngram_q4m/run_cpu_tests.sh directly; SAN=thread / SAN=address for sanitizers)"""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def test_hash_fixture_matches_python_port():
    sys.path.insert(0, os.path.join(ROOT, "tests", "ngram_q4m"))
    import gen_hash_vectors_q4m  # noqa: E402

    old = json.load(open(os.path.join(ROOT, "tests", "ngram_q4m", "hash_vectors_q4m.json")))
    assert old == gen_hash_vectors_q4m.build()


@pytest.mark.skipif(shutil.which(os.environ.get("CXX", "c++")) is None, reason="no C++ compiler")
def test_cpp_unit_tests(tmp_path):
    env = dict(os.environ, NGRAM_BUILD=str(tmp_path / "build"))
    r = subprocess.run([os.path.join(ROOT, "tools", "ngram_q4m", "run_cpu_tests.sh")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "NGRAM TESTS PASS" in out, out[-4000:]
