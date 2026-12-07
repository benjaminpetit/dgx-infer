"""S4: the qwen4_moe launcher's `--drafter {mtp,dflash}` / `--dflash-dir` options (server/launch_q4m.py). CPU only."""
import os

import pytest

from server import launch_q4m


@pytest.fixture(autouse=True)
def clean_env():
    for k in ("DGXI_SPEC_DRAFTER", "DGXI_DFLASH_DIR"):  # the launcher writes os.environ: restore it after every test
        os.environ.pop(k, None)
    yield
    for k in ("DGXI_SPEC_DRAFTER", "DGXI_DFLASH_DIR"):
        os.environ.pop(k, None)


def test_default_is_mtp_and_args_pass_through():
    rest = launch_q4m.drafter_args(["--port", "9", "--model", "/m"])
    assert rest == ["--port", "9", "--model", "/m"]
    assert "DGXI_SPEC_DRAFTER" not in os.environ


def test_mtp_needs_no_checkpoint():
    rest = launch_q4m.drafter_args(["--drafter", "mtp", "--port", "9"])
    assert rest == ["--port", "9"] and os.environ["DGXI_SPEC_DRAFTER"] == "mtp"


def test_dflash_missing_checkpoint_fails_fast(tmp_path):
    with pytest.raises(SystemExit) as ex:
        launch_q4m.drafter_args(["--drafter", "dflash", "--dflash-dir", str(tmp_path)])
    assert "checkpoint is missing" in str(ex.value)
    with pytest.raises(SystemExit):
        launch_q4m.drafter_args(["--drafter", "dflash"])  # no directory at all


def test_dflash_with_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"x")
    rest = launch_q4m.drafter_args(["--drafter", "dflash", "--dflash-dir", str(tmp_path), "--port", "9"])
    assert rest == ["--port", "9"]
    assert os.environ["DGXI_SPEC_DRAFTER"] == "dflash" and os.environ["DGXI_DFLASH_DIR"] == str(tmp_path)


def test_env_only():
    os.environ["DGXI_SPEC_DRAFTER"] = "dflash"  # the old way (env) is checked the same way
    with pytest.raises(SystemExit):
        launch_q4m.drafter_args([])
