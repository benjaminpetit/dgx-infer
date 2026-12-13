"""Entry point of the qwen4_moe container (docker/compose.q4m.yml): `python3 -m server.launch_q4m <the usual server arguments>`.

server/config.py caps --max-seq at 262144 by default. The qwen4_moe checkpoint has 1,048,576 positions (config.json), so this launcher raises the
cap in the config module before the arguments are parsed. Everything else is server.__main__.main()."""
import argparse
import os
import sys

import server.config as config

Q4M_MAX_SEQ_LIMIT = 1048576  # config.json max_position_embeddings of qwen4_moe


def _model_arg(argv):
    for i, a in enumerate(argv):
        if a == "--model" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--model="):
            return a.split("=", 1)[1]
    return "/model"  # review 2 (q10 H3): argparse's default of --model (server/config.py)


def image_args(argv):
    """The image-input flags of the qwen4_moe server (server/vision_q4m.py): -> (VisionLimits fields, the remaining argv). Parsed here, not in
    server/config.py, so that the shared argument parser never sees them."""
    from server import vision_q4m as v
    ap = argparse.ArgumentParser(prog="python3 -m server.launch_q4m", add_help=False, allow_abbrev=False)
    ap.add_argument("--image-max-count", type=int, default=v.DEFAULT_MAX_COUNT,
                    help="images per request (default 16; 0 turns image input off)")
    ap.add_argument("--image-max-bytes-mib", type=float, default=v.DEFAULT_MAX_BYTES_MIB, help="encoded bytes of one image in MiB (default 20)")
    ap.add_argument("--image-max-source-mp", type=float, default=v.DEFAULT_MAX_SOURCE_MP,
                    help="width * height of one source image in megapixels, checked before it is decoded (default 64; 0 = no limit)")
    ap.add_argument("--image-max-pixels", type=int, default=0,
                    help="lower the processor's pixel budget (longest_edge) to this many pixels per image; default 0 = the checkpoint's value "
                         "(16777216), which is what the reference uses")
    ap.add_argument("--image-max-tokens", type=int, default=0, help="image tokens of one request, all images together (default 0: only the context length limits it)")
    ap.add_argument("--image-fetch", action="store_true",
                    help="allow http(s) image URLs (SSRF-guarded, server/fetch_q4m.py). OFF by default: only data: URLs / base64 sources are accepted")
    ap.add_argument("--image-fetch-timeout", type=float, default=10.0, help="seconds for fetching one image (default 10)")
    a, rest = ap.parse_known_args(argv)
    for name, ok in (("--image-max-count", 0 <= a.image_max_count <= 256), ("--image-max-bytes-mib", 0 < a.image_max_bytes_mib <= 4096),
                     ("--image-max-source-mp", 0 <= a.image_max_source_mp <= 100000), ("--image-max-pixels", a.image_max_pixels >= 0),
                     ("--image-max-tokens", a.image_max_tokens >= 0), ("--image-fetch-timeout", 0 < a.image_fetch_timeout <= 600)):
        if not ok:
            raise SystemExit(f"invalid value for {name}")
    return dict(max_count=a.image_max_count, max_bytes=int(a.image_max_bytes_mib * (1 << 20)), max_source_pixels=int(a.image_max_source_mp * 1_000_000),
                max_pixels=a.image_max_pixels, max_tokens=a.image_max_tokens, fetch=bool(a.image_fetch), fetch_timeout=a.image_fetch_timeout), rest


def drafter_args(argv):
    """S4: `--drafter {mtp,dflash}` and `--dflash-dir DIR` of the qwen4_moe server -> the environment the engine reads (DGXI_SPEC_DRAFTER, DGXI_DFLASH_DIR;
    csrc/engine_q4m/dflash_q4m.cpp), -> the remaining argv. Without the flag the environment variables apply as before and the default stays MTP. A requested
    DFlash2 drafter whose checkpoint is missing stops the start here (and the engine's eager load throws if the checkpoint is unusable): no silent MTP fallback."""
    ap = argparse.ArgumentParser(prog="python3 -m server.launch_q4m", add_help=False, allow_abbrev=False)
    ap.add_argument("--drafter", choices=("mtp", "dflash"), default=None,
                    help="speculative drafter: mtp (default) or dflash (DFlash2 block drafter: greedy requests, restored from the prefix cache too)")
    ap.add_argument("--dflash-dir", default=None, help="DFlash2 checkpoint directory (config.json + model.safetensors); default env DGXI_DFLASH_DIR")
    a, rest = ap.parse_known_args(argv)
    if a.drafter is not None:
        os.environ["DGXI_SPEC_DRAFTER"] = a.drafter
    if a.dflash_dir:
        os.environ["DGXI_DFLASH_DIR"] = a.dflash_dir
    if os.environ.get("DGXI_SPEC_DRAFTER", "") == "dflash":
        d = os.environ.get("DGXI_DFLASH_DIR", "")
        if not d or not (os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "model.safetensors"))):
            raise SystemExit("--drafter dflash: the DFlash2 checkpoint is missing (--dflash-dir / DGXI_DFLASH_DIR must name a directory with config.json and "
                             f"model.safetensors; got {d!r})")
    return rest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    m = _model_arg(argv)
    from server import vision_q4m
    argv = drafter_args(argv)  # S4
    fields, argv = image_args(argv)
    vision_q4m.configure(**fields)
    try:  # a preprocessor_config.json this server does not reproduce (or --image-max-pixels outside the checkpoint's range) stops the start
        if fields["max_count"] != 0:  # review 4 (M1): --image-max-count 0 = image input off, nothing to validate
            vision_q4m.load_proc_config(m, fields["max_pixels"])
    except ValueError as ex:
        if not str(ex).startswith("no preprocessor_config.json"):  # a missing file only disables images (logged by the host)
            raise SystemExit(f"qwen4_moe image input: {ex}")
    config.MAX_SEQ_LIMIT = Q4M_MAX_SEQ_LIMIT
    # qwen4_moe serves bf16 K / V: `--kv-fmt auto` (server/config.py) would pick FP8 above 131072, which the review (H1) found corrupts the prefix cache's
    # pages (1024 B row stride against 512 B FP8 rows) and which saves no memory (engine.cpp allocates bf16 size). An explicit --kv-fmt is respected.
    if not any(a == "--kv-fmt" or a.startswith("--kv-fmt=") for a in argv):
        argv = argv + ["--kv-fmt", "bf16"]
    sys.argv = [sys.argv[0]] + argv  # review 2: an explicit argv is what the server parses (it used to be ignored when --kv-fmt was present)
    from server.__main__ import main as server_main
    server_main()


if __name__ == "__main__":
    main()
