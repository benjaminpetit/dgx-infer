"""Server configuration (CLI flags) and the generation_config.json sampling defaults."""
import argparse
import json
import os
from dataclasses import dataclass, field

MAX_SEQ_LIMIT = 262144  # default cap; server.launch_q4m raises it to the model's 1,048,576 positions; the engine's load-time memory check is the memory guard
CACHE_GIB_256K = 1.5  # default prefix-cache budget above max_seq 131072 (measured margin)
NGRAM_MODES = ("resident", "shadow", "disk")
NGRAM_MODE_ID = {"resident": 0, "shadow": 1, "disk": 2}  # EngineOpts.ngram_mode
DEFAULT_MAX_SEQ = 131072  # H1 deployment (owner decision): 128K context, bf16 k / v cache, 2 GiB cache ; --max-seq 262144 (FP8 k / v) stays available


@dataclass
class ServerConfig:
    model: str = "/model"
    host: str = "0.0.0.0"
    port: int = 8000
    max_seq: int = DEFAULT_MAX_SEQ
    kv_fmt: int = 0  # 0 bf16 k / v cache, 1 FP8 E4M3 (parse_args "auto": FP8 above max_seq 131072, where bf16 does not fit)
    served_name: str = "Qwen4-35B-A3B"
    opts: str = "{}"
    spec_k: int = -1
    max_queue: int = 16
    api_key: str = ""
    default_thinking: str = "template"
    anthropic_default_thinking: str = "template"
    cache_gib: float = 2.0  # parse_args: default_cache_gib(max_seq) unless --cache-gib is given
    cache_gib_given: bool = True  # Q8: False = --cache-gib was not given (qwen4_moe derives its budget from the free memory, server/engine_q4m.py)
    no_cache: bool = False
    fake: bool = False
    log_requests: bool = False
    max_body_bytes: int = 32 << 20  # H1/C8: request body cap (413 above it); --max-body-mib
    # PLE n-gram table placement (docs/qwen4_results.md): resident (default, unchanged), shadow (resident + every step
    # also staged from the sidecar and compared), disk (the PLE table is not allocated; rows come from the sidecar)
    ngram_table: str = "resident"
    ngram_sidecar: str = ""
    ngram_threads: int = 128
    ngram_lru_mib: int = 128
    ngram_early: bool = True
    ngram_direct: bool = True
    ngram_timeout_ms: int = 30000
    gen_defaults: dict = field(default_factory=dict)
    eos_ids: list = field(default_factory=list)
    strict_sampling: bool = False  # qwen4_moe (model_select.adapt_config): sampling parameters the engine would reject late are 400s (convert._strict_sampling)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m server")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ,
                    help=f"context length in tokens (prompt + completion), at most {MAX_SEQ_LIMIT}")
    ap.add_argument("--kv-fmt", default="auto", choices=["auto", "bf16", "fp8", "0", "1"],
                    help="KV cache format of the attention k / v rows: bf16 or fp8 (E4M3, vLLM's kv_cache_dtype fp8 semantics; "
                         "halves the k / v bytes). auto (default): fp8 above --max-seq 131072 (256K does not fit with bf16), "
                         "else bf16")
    ap.add_argument("--served-name", default="Qwen4-35B-A3B")
    ap.add_argument("--opts", default="{}", help="JSON merged over RECOMMENDED_OPTS")
    ap.add_argument("--spec-k", type=int, default=-1, help="drafts per cycle 1..7, -1 = auto")
    ap.add_argument("--max-queue", type=int, default=16)
    ap.add_argument("--api-key", default=os.environ.get("DGXI_API_KEY", ""))
    ap.add_argument("--default-thinking", choices=["template", "on", "off"], default="template")
    ap.add_argument("--anthropic-default-thinking", choices=["template", "on", "off"], default="template")
    ap.add_argument("--cache-gib", type=float, default=None,
                    help="prefix cache budget in GiB (default: 3 up to max_seq 16384, 2 above)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--fake", action="store_true", help="FakeEngine (CPU, scripted output) instead of the CUDA engine")
    ap.add_argument("--log-requests", action="store_true", help="log one line per request (Gen._log)")
    ap.add_argument("--max-body-mib", type=int, default=32, help="request body size cap in MiB (HTTP 413 above it)")
    ap.add_argument("--ngram-table", choices=NGRAM_MODES, default="resident",
                    help="where the 19 GiB PLE n-gram table lives: resident (default: device memory, as before), shadow (resident, and "
                         "every step also stages its rows from the sidecar and compares them: validation), disk (not allocated, rows are "
                         "read from the sidecar by a pread pool; frees 19 GiB for KV and the prefix cache)")
    ap.add_argument("--ngram-sidecar", default=os.environ.get("DGXI_NGRAM_SIDECAR", ""),
                    help="path of the PLE sidecar built by ngram_sidecar_q4m (required with shadow / disk; not inside the read-only model "
                         "mount; $DGXI_NGRAM_SIDECAR)")
    ap.add_argument("--ngram-threads", type=int, default=128, help="sidecar pread pool size = queue depth (1-256; 128 measured best)")
    ap.add_argument("--ngram-lru-mib", type=int, default=128, help="host row cache of the sidecar reader in MiB (total memory)")
    ap.add_argument("--ngram-early", type=int, choices=[0, 1], default=1,
                    help="1 (default): start reading the next speculative cycle's rows while the drafter chain runs")
    ap.add_argument("--ngram-direct", type=int, choices=[0, 1], default=1, help="O_DIRECT sidecar reads (0 only for tests on tmpfs)")
    ap.add_argument("--ngram-timeout-ms", type=int, default=30000,
                    help="a staging read of the sidecar that takes longer than this fails that request (stalled disk); 100-600000")
    a = ap.parse_args(argv)
    for name, ok in (("--port", 1 <= a.port <= 65535), ("--spec-k", a.spec_k == -1 or 1 <= a.spec_k <= 7),
                     ("--max-queue", a.max_queue >= 1), ("--max-body-mib", a.max_body_mib >= 1),
                     ("--cache-gib", a.cache_gib is None or 0 <= a.cache_gib <= 1024)):  # NaN fails the comparison
        if not ok:
            raise SystemExit(f"invalid value for {name}")
    for name, ok in (("--ngram-threads", 1 <= a.ngram_threads <= 256), ("--ngram-lru-mib", 1 <= a.ngram_lru_mib <= 65536),
                     ("--ngram-timeout-ms", 100 <= a.ngram_timeout_ms <= 600000)):
        if not ok:
            raise SystemExit(f"invalid value for {name}")
    if a.ngram_table != "resident":
        if not a.ngram_sidecar:
            raise SystemExit(f"--ngram-table {a.ngram_table} needs --ngram-sidecar PATH (build it with ngram_sidecar_q4m build)")
        if not a.fake and not os.path.isfile(a.ngram_sidecar):
            raise SystemExit(f"--ngram-sidecar {a.ngram_sidecar}: no such file (build it with ngram_sidecar_q4m build --model DIR --out PATH)")
        mdir = os.path.realpath(a.model)
        side = os.path.realpath(a.ngram_sidecar)
        if side == mdir or side.startswith(mdir + os.sep):
            raise SystemExit(f"--ngram-sidecar {a.ngram_sidecar} is inside the model directory (a read-only mount): use another path")
    if not 1 <= a.max_seq <= MAX_SEQ_LIMIT:
        raise SystemExit(f"--max-seq {a.max_seq} is outside [1, {MAX_SEQ_LIMIT}] (the model's max_position_embeddings)")
    a.kv_fmt = default_kv_fmt(a.max_seq) if a.kv_fmt == "auto" else (1 if a.kv_fmt in ("fp8", "1") else 0)
    a.cache_gib_given = a.cache_gib is not None
    if a.cache_gib is None:
        a.cache_gib = default_cache_gib(a.max_seq, a.kv_fmt)
    a.max_body_bytes = a.max_body_mib << 20
    del a.max_body_mib
    a.ngram_early = bool(a.ngram_early)
    a.ngram_direct = bool(a.ngram_direct)
    cfg = ServerConfig(**{k: v for k, v in vars(a).items()})
    load_model_defaults(cfg)
    from server.model_select import adapt_config  # qwen4_moe option checks
    adapt_config(cfg)
    return cfg


def ngram_engine_opts(cfg):
    """EngineOpts keys of the PLE table placement; empty for resident, so the default engine opts are exactly what they were."""
    mode = getattr(cfg, "ngram_table", "resident")
    if mode == "resident":
        return {}
    return {"ngram_mode": NGRAM_MODE_ID[mode], "ngram_sidecar": cfg.ngram_sidecar, "ngram_threads": int(cfg.ngram_threads),
            "ngram_lru_mib": int(cfg.ngram_lru_mib), "ngram_early": bool(cfg.ngram_early), "ngram_direct": bool(cfg.ngram_direct),
            "ngram_timeout_ms": int(getattr(cfg, "ngram_timeout_ms", 30000))}


def default_kv_fmt(max_seq):
    """FP8 k / v above 131072 (bf16 leaves 2.6 GiB free at 262144, below the 4 GiB reserve), bf16 up to it."""
    return 1 if max_seq > 131072 else 0


def default_cache_gib(max_seq, kv_fmt=0):
    """Light snapshots (116 MB + copy-on-write pages) make 2 GiB enough at long context, where the larger state leaves
    less free memory; 3 GiB stays up to 16384. CACHE_GIB_256K above 131072 (what
    fits next to the 4 GiB reserve at max_seq 262144 with the FP8 k / v cache)."""
    if max_seq <= 16384:
        return 3.0
    return 2.0 if max_seq <= 131072 else CACHE_GIB_256K


def load_model_defaults(cfg):
    p = os.path.join(cfg.model, "generation_config.json")
    gc = json.load(open(p)) if os.path.exists(p) else {}
    cfg.gen_defaults = {k: gc[k] for k in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty",
                                           "presence_penalty", "frequency_penalty") if k in gc}
    eos = gc.get("eos_token_id", [])
    cfg.eos_ids = [int(x) for x in (eos if isinstance(eos, list) else [eos])]
    return cfg
