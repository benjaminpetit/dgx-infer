"""Model setup (docs/qwen4_plan.md section 5.4): this server serves one model, qwen4_moe (local-inference-lab Qwen4-35B-A3B-NVFP4), so the tokenizer
(server/tokenizer_q4m.py), chat template (server/template_q4m.py), output parsers (server/toolparse_q4m.py) and engine module (_dgxi_q4m, server/engine_q4m.py)
are fixed. A real (non --fake) server refuses a model directory whose config.json model_type is not qwen4_moe (make_engine_host)."""
import json
import os

Q4M_TYPE = "qwen4_moe"
Q4M_SERVED_NAME = "Qwen4-35B-A3B"
Q4M_IM_END = 248046  # <|im_end|>, generation_config.json eos_token_id [248046, 248044]


def model_type(model_dir):
    """config.json `model_type` of the model directory, or None (no / unreadable config.json)."""
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            t = json.load(f).get("model_type")
    except (OSError, ValueError, AttributeError):
        return None
    return t if isinstance(t, str) else None


def is_q4m(model_dir):
    return model_type(model_dir) == Q4M_TYPE


def make_tok(model_dir):
    from server.tokenizer_q4m import Tok4
    return Tok4(model_dir)


def make_template(model_dir, tok):
    from server.template_q4m import ChatTemplate4
    return ChatTemplate4(model_dir, tok)


def make_fake_engine(model_dir=None):
    """The scripted CPU engine (tests, --fake): same start / depth surface as the real engine."""
    from server.engine_q4m import Q4mFakeEngine
    return Q4mFakeEngine()


def make_fake_host(cfg, template, tok):
    """FakeHost with a scripted engine for --fake (CPU)."""
    from server.engine import FakeHost
    from server.engine_q4m import Q4mFakeEngine
    from server.engine_q4m import q4m_front_end_hooks
    return q4m_front_end_hooks(FakeHost(cfg, template, Q4mFakeEngine(tok.encode("Thinking about it.</think>Hello from the fake engine.")
                                                                     + list(cfg.eos_ids[:1]))))


def make_engine_host(cfg, template):
    if not is_q4m(cfg.model):
        raise SystemExit(f"{cfg.model}: config.json model_type is {model_type(cfg.model)!r}; this server serves only {Q4M_TYPE} (Qwen4-35B-A3B-NVFP4)")
    from server.engine_q4m import Q4mEngineHost
    return Q4mEngineHost(cfg, template)


def adapt_config(cfg):
    """Called by parse_args after the generic setup: the qwen4_moe option checks. They apply to a model directory whose config.json says qwen4_moe; any
    other directory (CPU tests with a stub directory, --fake runs) is left as parsed, and a real server refuses it in make_engine_host."""
    if not is_q4m(cfg.model):
        return cfg
    # --ngram-table resident | shadow | disk: the PLE table placement of the qwen4_moe engine (csrc/engine_q4m/ple_q4m_stage.cpp, sidecar built by
    # ngram_sidecar_q4m). Default resident.
    cfg.strict_sampling = True  # review fixes (M4)
    if int(getattr(cfg, "kv_fmt", 0)):  # review 2 (M4 / q10 H3): FP8 K / V corrupts prefix-cache page copies (page stride); not supported until the stride is fixed
        raise SystemExit("qwen4_moe: FP8 K / V (--kv-fmt fp8, or --kv-fmt auto with --max-seq above 131072) is not supported with the prefix cache and the slots "
                         "(its page copies use the bf16 row stride): pass --kv-fmt bf16 (server.launch_q4m does this by default)")
    # review fixes (gap 7): the stop ids come from generation_config.json only; without <|im_end|> the engine would never stop on it
    if not cfg.fake and Q4M_IM_END not in cfg.eos_ids:
        raise SystemExit(f"qwen4_moe: generation_config.json of {cfg.model} does not list eos_token_id {Q4M_IM_END} (<|im_end|>): "
                         f"the engine would not stop at the end of a turn (eos_ids = {cfg.eos_ids})")
    if not cfg.api_key and cfg.host not in ("127.0.0.1", "localhost", "::1"):  # review fixes (M2): the owner's LAN deployment; say so in the log
        import logging
        logging.getLogger("dgxi").warning("qwen4_moe: listening on %s without an API key (DGXI_API_KEY): any host that can reach the port can use the "
                                          "server, incl. x-dgxi-debug. Bind with DGXI_BIND=127.0.0.1 (compose) or set DGXI_API_KEY.", cfg.host)
    return cfg
