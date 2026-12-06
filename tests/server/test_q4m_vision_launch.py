"""Image flags of the qwen4_moe launcher (server/launch_q4m.py): parsed out of argv for a qwen4_moe model only, defaults, validation, and the other model's
argument handling unchanged. No GPU, no engine: server.__main__.main is replaced by a recorder."""
import json
import sys

import pytest

import server.config as config
from server import launch_q4m, vision_q4m
from server.config import parse_args


@pytest.fixture(autouse=True)
def restore(monkeypatch):
    saved = vision_q4m.VisionLimits(**vars(vision_q4m.LIMITS))
    limit = config.MAX_SEQ_LIMIT
    argv = list(sys.argv)
    yield
    for k, val in vars(saved).items():
        setattr(vision_q4m.LIMITS, k, val)
    config.MAX_SEQ_LIMIT = limit
    sys.argv = argv


def mkmodel(tmp_path, mtype, name, pre=None):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": mtype}))
    (d / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044]}))
    if pre is not None:
        (d / "preprocessor_config.json").write_text(json.dumps(pre))
    return str(d)


GOOD = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "image_processor_type": "Qwen2VLImageProcessorFast"}


def run(monkeypatch, argv):
    seen = []
    import server.__main__ as m
    monkeypatch.setattr(m, "main", lambda: seen.append(list(sys.argv[1:])))
    launch_q4m.main(argv)
    return seen[0]


def test_defaults_are_the_documented_ones():
    lim = vision_q4m.VisionLimits()
    assert (lim.max_count, lim.max_bytes, lim.max_source_pixels, lim.max_pixels, lim.max_tokens, lim.fetch, lim.fetch_timeout) == \
        (16, 20 << 20, 64_000_000, 0, 0, False, 10.0)


def test_q4m_launcher_takes_the_image_flags_out(monkeypatch, tmp_path):
    q = mkmodel(tmp_path, "qwen4_moe", "q", GOOD)
    out = run(monkeypatch, ["--model", q, "--max-seq", "4096", "--image-max-count", "3", "--image-max-bytes-mib", "2.5", "--image-max-source-mp", "10",
                            "--image-max-pixels", "1048576", "--image-max-tokens", "9000", "--image-fetch", "--image-fetch-timeout", "4"])
    assert "--image-fetch" not in out and not any(a.startswith("--image") for a in out)  # the shared parser never sees them
    assert out == ["--model", q, "--max-seq", "4096", "--kv-fmt", "bf16"]
    lim = vision_q4m.LIMITS
    assert (lim.max_count, lim.max_bytes, lim.max_source_pixels, lim.max_pixels, lim.max_tokens, lim.fetch, lim.fetch_timeout) == \
        (3, int(2.5 * (1 << 20)), 10_000_000, 1048576, 9000, True, 4.0)
    out = run(monkeypatch, ["--model", q])
    assert vision_q4m.LIMITS.fetch is False and vision_q4m.LIMITS.max_count == 16 and vision_q4m.LIMITS.max_pixels == 0  # defaults, fetch OFF
    cfg = parse_args(out)  # what is left parses like before
    assert cfg.served_name == "Qwen4-35B-A3B"


def test_invalid_values_and_config_errors(monkeypatch, tmp_path):
    q = mkmodel(tmp_path, "qwen4_moe", "q", GOOD)
    for bad in (["--image-max-count", "-1"], ["--image-max-count", "1000"], ["--image-max-bytes-mib", "0"], ["--image-max-source-mp", "-2"],
                ["--image-max-tokens", "-1"], ["--image-fetch-timeout", "0"]):
        with pytest.raises(SystemExit, match="invalid value"):
            run(monkeypatch, ["--model", q] + bad)
    with pytest.raises(SystemExit, match="image-max-pixels"):  # above the checkpoint's budget
        run(monkeypatch, ["--model", q, "--image-max-pixels", "99999999"])
    bad_cfg = mkmodel(tmp_path, "qwen4_moe", "b", dict(GOOD, patch_size=14))
    with pytest.raises(SystemExit, match="patch_size"):  # a processor config this server does not implement stops the start
        run(monkeypatch, ["--model", bad_cfg])
    no_cfg = mkmodel(tmp_path, "qwen4_moe", "n")  # no preprocessor_config.json: text still serves, images are refused (logged by the host)
    assert run(monkeypatch, ["--model", no_cfg])[:2] == ["--model", no_cfg]


def test_other_model_arguments_are_untouched(monkeypatch, tmp_path):
    e = mkmodel(tmp_path, "qwen4_exp", "e")
    out = run(monkeypatch, ["--model", e, "--port", "9000"])
    assert out == ["--model", e, "--port", "9000"]                       # no --kv-fmt added, nothing parsed
    assert vision_q4m.LIMITS.max_count == 16
    with pytest.raises(SystemExit):                                       # the shared parser rejects an image flag for the other model, as any unknown flag
        parse_args(["--model", e, "--image-fetch"])
