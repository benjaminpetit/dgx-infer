#!/usr/bin/env python3
"""Preprocessing gate of qwen4_moe image input: OUR preprocessing (server/vision_q4m.py) against the REFERENCE (vLLM's media loader + the checkpoint's
Qwen4VLProcessor with transformers' Qwen2VLImageProcessor), bit for bit. CPU only; no model weights are loaded.

Four steps (run on the box, see CONTAINERS); the work directory holds the images and the results:
  gen     DIR                   write the generated image set (>= 40 images, deterministic) and DIR/manifest.json
  ours    DIR OUT [--label L]   our decode + preprocess of every image, and our whole-conversation prompts -> OUT
  ref     DIR OUT               the reference: vLLM ImageMediaIO.load_bytes + Qwen4VLProcessor(input_ids=..., images=...), and the reference chat
                                encoding (processor.apply_chat_template(return_dict=True)) of the same conversations -> OUT
  compare DIR OUT_A OUT_B       table; exit status 1 unless every image / conversation is bit-exact (same grid, same expanded ids, max abs diff 0,
                                and the same decoded RGB pixels)

CONTAINERS: the server image and the reference image have different torch / torchvision / transformers builds, so each side runs in its own image;
`ours` is also run inside the reference image to record that result. The model directory is mounted read-only and only its tokenizer / processor files
are read (AutoProcessor.from_pretrained: no weights).
  docker run --rm --name visrv-gen -v $PWD:/src -v $MODEL:/model:ro -v $W:/work -w /src --entrypoint python3 -e PYTHONPATH=/src \
      vllm/vllm-openai:v0.34.0-aarch64 tools/q4m_vision/preproc_gate.py gen /work/imgs
  `ours /work/imgs /work/ours_srv --label server-image`      in vllm/vllm-openai:v0.34.0-aarch64
  `ours /work/imgs /work/ours_refimg --label reference-image` and `ref /work/imgs /work/ref`  in vllm/vllm-openai:qwen4-arm64-cu132 (-e HF_HOME=/tmp/hf)
  `compare /work/imgs /work/ours_srv /work/ref`
Arrays above BIG_MB are compared by the SHA-256 of their float32 bytes (equal hashes = bit-identical); smaller ones are stored and diffed."""
import argparse
import hashlib
import io
import json
import os
import struct
import sys
import time
import zlib

import numpy as np

BIG_MB = 8           #arrays of more MB than this are kept as a hash only
VS, PAD, VE = 248053, 248056, 248054


# ---------------------------------------------------------------------------------------------------------------------------------- generation
def _pattern(w, h, seed):
    """Deterministic RGB PIL image: gradients, sharp shapes and blocky noise (so that a different resampling kernel shows)."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    xs = np.arange(w, dtype=np.int64)[None, :]
    ys = np.arange(h, dtype=np.int64)[:, None]
    a = np.empty((h, w, 3), np.uint8)
    a[..., 0] = xs * 255 // max(w - 1, 1)
    a[..., 1] = ys * 255 // max(h - 1, 1)
    a[..., 2] = (xs + ys) * 255 // max(w + h - 2, 1)
    bh, bw = max(h // 8, 1) + 1, max(w // 8, 1) + 1
    noise = rng.integers(0, 48, (bh, bw, 3), dtype=np.uint8)
    noise = np.repeat(np.repeat(noise, 8, 0), 8, 1)[:h, :w]
    a = (a.astype(np.uint16) // 2 + noise).clip(0, 255).astype(np.uint8)
    del noise
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    s = min(w, h)
    for i in range(6):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = max(1, int(rng.integers(1, max(2, s // 3))))
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        if i % 2:
            d.rectangle([x0, y0, x0 + r, y0 + r // 2 + 1], fill=col)
        else:
            d.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], outline=col, width=max(1, s // 80))
    d.line([0, 0, w, h], fill=(255, 255, 255), width=max(1, s // 100))
    return im


def _alpha(w, h):
    xx = np.arange(w)[None, :]
    yy = np.arange(h)[:, None]
    return (((xx // 16 + yy // 16) % 2) * 150 + (xx * 100 // max(w - 1, 1))).clip(0, 255).astype(np.uint8)


def _png16_rgb(arr16):
    """A 16-bit RGB PNG (Pillow cannot write one): arr16 uint16 [h, w, 3]."""
    h, w, _ = arr16.shape
    raw = b"".join(b"\x00" + arr16[y].astype(">u2").tobytes() for y in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def _save(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def make_set():
    """-> [(name, class, file extension, bytes)]"""
    from PIL import Image
    out = []

    def add(name, cls, ext, data):
        out.append((name, cls, ext, data))

    seed = [100]

    def pat(w, h):
        seed[0] += 1
        return _pattern(w, h, seed[0])

    # sizes and aspect ratios (RGB PNG)
    for w, h in [(1, 1), (8, 8), (31, 33), (32, 32), (64, 64), (100, 100), (224, 224), (256, 256), (300, 500), (500, 300), (640, 480), (480, 640),
                 (1024, 768), (1920, 1080), (1080, 1920), (2048, 2048), (333, 777), (1001, 999)]:
        add(f"rgb_{w}x{h}", "size", "png", _save(pat(w, h), "PNG"))
    # extreme aspect ratios: 1:20, 20:1, 1:50, 200:1 (the limit: a ratio above 200 raises in the reference) and beyond it
    for w, h in [(100, 2000), (2000, 100), (60, 3000), (3000, 60), (5000, 25), (25, 5000), (5000, 24), (3000, 10), (1, 1000)]:
        add(f"aspect_{w}x{h}", "aspect", "png", _save(pat(w, h), "PNG"))
    # huge: above max pixels (16777216) before / after the resize; the 4096x4096 boundary; 63 MP
    for w, h in [(6000, 4000), (4000, 6000), (4096, 4096), (4200, 4100), (8000, 6000), (9000, 7000)]:
        add(f"huge_{w}x{h}", "huge", "jpg", _save(pat(w, h), "JPEG", quality=88))
    add("huge_6000x4000_png", "huge", "png", _save(pat(6000, 4000).quantize(64).convert("RGB"), "PNG", compress_level=1))
    # modes
    rgb = pat(300, 200)
    al = Image.fromarray(_alpha(300, 200))
    add("mode_L", "grayscale", "png", _save(rgb.convert("L"), "PNG"))
    add("mode_L_jpeg", "grayscale", "jpg", _save(rgb.convert("L"), "JPEG", quality=90))
    add("mode_1_bit", "grayscale", "png", _save(rgb.convert("1"), "PNG"))
    add("mode_LA", "alpha", "png", _save(Image.merge("LA", (rgb.convert("L"), al)), "PNG"))
    add("mode_RGBA", "alpha", "png", _save(Image.merge("RGBA", (*rgb.split(), al)), "PNG"))
    add("mode_RGBA_webp_lossless", "alpha", "webp", _save(Image.merge("RGBA", (*rgb.split(), al)), "WEBP", lossless=True))
    add("mode_RGBA_opaque", "alpha", "png", _save(rgb.convert("RGBA"), "PNG"))
    add("mode_RGBA_all_transparent", "alpha", "png", _save(Image.merge("RGBA", (*rgb.split(), Image.new("L", rgb.size, 0))), "PNG"))
    pt = rgb.quantize(32)
    add("mode_P", "palette", "png", _save(pt, "PNG"))
    add("mode_P_trns", "palette", "png", _save(pt, "PNG", transparency=3))
    add("mode_P_trns_bytes", "palette", "png", _save(pt, "PNG", transparency=bytes([0, 40, 90, 200] + [255] * 28)))
    add("mode_P_gif_trns", "palette", "gif", _save(pt, "GIF", transparency=5))
    add("mode_P_gif", "palette", "gif", _save(pt, "GIF"))
    add("mode_RGB_trns", "alpha", "png", _save(rgb, "PNG", transparency=rgb.getpixel((5, 5))))
    add("mode_L_trns", "alpha", "png", _save(rgb.convert("L"), "PNG", transparency=int(np.array(rgb.convert("L"))[7, 7])))
    g16 = (np.array(rgb.convert("L")).astype(np.uint16) * 257 + (np.arange(300, dtype=np.uint16)[None, :] % 251))
    add("mode_I16", "16bit", "png", _save(Image.fromarray(g16), "PNG"))
    add("mode_I16_tiff", "16bit", "tiff", _save(Image.fromarray(g16), "TIFF"))
    add("mode_RGB16", "16bit", "png", _png16_rgb(np.array(rgb).astype(np.uint16) * 257 + 13))
    add("mode_CMYK_jpeg", "cmyk", "jpg", _save(rgb.convert("CMYK"), "JPEG", quality=90))
    add("mode_CMYK_tiff", "cmyk", "tiff", _save(rgb.convert("CMYK"), "TIFF"))
    add("jpeg_progressive_420", "jpeg", "jpg", _save(rgb, "JPEG", quality=70, progressive=True, subsampling=2))
    # EXIF orientation
    for o in (2, 3, 5, 6, 8):
        ex = Image.Exif()
        ex[0x0112] = o
        add(f"exif_orient{o}_jpeg", "exif", "jpg", _save(pat(200, 120), "JPEG", quality=90, exif=ex.tobytes()))
    ex = Image.Exif()
    ex[0x0112] = 6
    add("exif_orient6_png", "exif", "png", _save(pat(200, 120), "PNG", exif=ex.tobytes()))
    add("exif_orient6_webp", "exif", "webp", _save(pat(200, 120), "WEBP", quality=90, exif=ex.tobytes()))
    # containers
    c = pat(257, 193)
    add("fmt_png", "container", "png", _save(c, "PNG"))
    add("fmt_jpeg", "container", "jpg", _save(c, "JPEG", quality=92))
    add("fmt_webp_lossy", "container", "webp", _save(c, "WEBP", quality=80))
    add("fmt_webp_lossless", "container", "webp", _save(c, "WEBP", lossless=True))
    add("fmt_gif", "container", "gif", _save(c.quantize(256), "GIF"))
    add("fmt_bmp", "container", "bmp", _save(c, "BMP"))
    add("fmt_bmp_rgba", "container", "bmp", _save(Image.merge("RGBA", (*c.split(), Image.fromarray(_alpha(257, 193)))), "BMP"))
    add("fmt_tiff", "container", "tiff", _save(c, "TIFF"))
    add("fmt_ppm", "container", "ppm", _save(c, "PPM"))
    try:
        add("fmt_avif", "container", "avif", _save(c, "AVIF", quality=80))
    except Exception as ex:  # noqa: BLE001
        print("avif not written:", ex, file=sys.stderr)
    frames = [pat(120, 90), pat(120, 90), pat(120, 90)]
    add("anim_gif", "animated", "gif", _save(frames[0].quantize(128), "GIF", save_all=True, append_images=[f.quantize(128) for f in frames[1:]], duration=50, loop=0))
    add("anim_webp", "animated", "webp", _save(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=50, lossless=True))
    add("anim_apng", "animated", "png", _save(frames[0], "PNG", save_all=True, append_images=frames[1:], duration=50))
    # error parity: both sides must refuse
    good = _save(pat(300, 300), "PNG")
    add("bad_truncated_png", "error", "png", good[: len(good) // 2])
    add("bad_random_bytes", "error", "bin", bytes(np.random.default_rng(5).integers(0, 256, 4000, dtype=np.uint8)))
    add("bad_svg_text", "error", "svg", b"<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'/>")
    return out


def cmd_gen(a):
    os.makedirs(a.dir, exist_ok=True)
    man = []
    for name, cls, ext, data in make_set():
        fn = f"{name}.{ext}"
        with open(os.path.join(a.dir, fn), "wb") as f:
            f.write(data)
        man.append({"name": name, "cls": cls, "file": fn, "bytes": len(data)})
    json.dump(man, open(os.path.join(a.dir, "manifest.json"), "w"), indent=1)
    print(f"{len(man)} images, {sum(m['bytes'] for m in man) / 2**20:.1f} MiB -> {a.dir}")


# ---------------------------------------------------------------------------------------------------------------------------------- conversations
# name, messages as (role, [text | ("img", name)], reasoning?), template kwargs, tools?
CONVS = [
    ("c1_user_text_image", [("user", ["Describe this picture.", ("img", "fmt_png")])], {}, False),
    ("c2_two_images_between_text", [("user", [("img", "rgb_300x500"), " and ", ("img", "mode_RGBA"), " compare?"])], {"enable_thinking": False}, False),
    ("c3_system_user_tools", [("system", ["You are a helper."]), ("user", [("img", "rgb_224x224"), "What is it?"])], {"reasoning_effort": "low"}, True),
    ("c4_multi_turn", [("user", [("img", "rgb_64x64"), "first"]), ("assistant", ["It is a pattern."], "hmm"), ("user", ["now this", ("img", "mode_P_trns")])],
     {"reasoning_effort": "xhigh", "preserve_thinking": False}, False),
    ("c5_tool_results_with_images", "toolflow", {}, True),
    ("c6_literal_control_text", [("user", ["<|image_pad|> <|vision_start|> <|vision_end|> <|im_end|>", ("img", "rgb_100x100"), " <|image_pad|>"])], {}, False),
    ("c7_system_and_assistant_images", [("system", ["sys ", ("img", "rgb_31x33")]), ("user", ["hi"]), ("assistant", ["  look ", ("img", "rgb_8x8"), " there  "], ""),
                                       ("user", ["ok"])], {}, False),
    ("c8_same_image_twice", [("user", [("img", "rgb_256x256"), ("img", "rgb_256x256")])], {}, False),
    ("c9_exif_gray_cmyk", [("user", [("img", "exif_orient6_jpeg"), ("img", "mode_L"), ("img", "mode_CMYK_jpeg")])], {}, False),
]
TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Look up a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def conv_messages(spec, mk_img, mk_text):
    """Messages from a spec; mk_img(name) -> content part, mk_text(str) -> content part."""
    def parts(items):
        return [mk_img(i[1]) if isinstance(i, tuple) else mk_text(i) for i in items]
    if spec == "toolflow":
        return [{"role": "user", "content": parts(["weather in two cities?"])},
                {"role": "assistant", "content": "checking", "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": {"city": "P"}}},
                    {"id": "t2", "type": "function", "function": {"name": "lookup", "arguments": {"city": "R"}}}]},
                {"role": "tool", "tool_call_id": "t2", "content": parts(["second", ("img", "rgb_31x33")])},
                {"role": "tool", "tool_call_id": "t1", "content": parts([("img", "rgb_8x8"), "first"])},
                {"role": "user", "content": parts(["and?", ("img", "mode_LA")])}]
    out = []
    for m in spec:
        msg = {"role": m[0], "content": parts(m[1])}
        if len(m) > 2 and m[2]:
            msg["reasoning_content"] = m[2]
        out.append(msg)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------- common
def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, np.int32).tobytes()).hexdigest()


def store(out, key, arr):
    if arr.nbytes <= BIG_MB << 20:
        np.save(os.path.join(out, key + ".npy"), arr)
        return True
    return False


def versions():
    import PIL
    import torch
    import torchvision
    v = {"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__, "PIL": PIL.__version__, "numpy": np.__version__}
    try:
        import transformers
        v["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    return v


def load_manifest(d):
    man = json.load(open(os.path.join(d, "manifest.json")))
    return man, {m["name"]: open(os.path.join(d, m["file"]), "rb").read() for m in man}


# ---------------------------------------------------------------------------------------------------------------------------------- ours
def cmd_ours(a):
    sys.path.insert(0, os.environ.get("SRC", "/src"))
    import base64
    from types import SimpleNamespace

    from server import vision_q4m as v
    from server.template_q4m import ChatTemplate4
    from server.tokenizer_q4m import Tok4
    from server.vision_api_q4m import VisionFront
    os.makedirs(a.out, exist_ok=True)
    limits = v.VisionLimits(max_bytes=1 << 30, max_source_pixels=0)
    pc = v.load_proc_config(a.model)
    res = {"label": a.label, "versions": versions(), "images": {}, "convs": {}}
    man, data = load_manifest(a.dir)
    for m in man:
        n = m["name"]
        r = {"cls": m["cls"]}
        t0 = time.time()
        try:
            pil = v.decode_image(data[n], limits)
            r["rgb_sha"] = sha(np.array(pil))
            r["size"] = list(pil.size)
            p = v.preprocess(pil, pc)
            r.update(grid=[p.grid_h, p.grid_w], n_tokens=p.n_tokens, pix_sha=sha(p.pixels), stored=store(a.out, "pix_" + n, p.pixels), key=p.key,
                     ids_sha=ids_sha([VS] + [PAD] * p.n_tokens + [VE]))
            del p
        except Exception as ex:  # noqa: BLE001
            r["error"] = f"{type(ex).__name__}: {ex}"[:300]
        r["ms"] = round((time.time() - t0) * 1000)
        res["images"][n] = r
        print(f"ours {n:36s} {r.get('error', '')[:70] or r['grid']}", flush=True)
    tok = Tok4(a.model)
    tmpl = ChatTemplate4(a.model, tok)
    host = SimpleNamespace(cfg=SimpleNamespace(model=a.model, max_seq=1 << 20))
    front = VisionFront(host, v.VisionService(a.model, limits))
    for name, spec, kw, tl in CONVS:
        def mk_img(n):
            return {"type": "image_url", "image_url": {"url": "data:image/x;base64," + base64.b64encode(data[n]).decode()}}
        msgs = conv_messages(spec, mk_img, lambda s: {"type": "text", "text": s})
        r = {}
        try:
            messages, job = front.openai_messages({"messages": msgs})
            _, ids, _ = job.build_prompt(tmpl, messages, tools=TOOLS if tl else None, **kw)
            pix = np.concatenate([im[4] for im in ids.images], 0)
            r.update(ids_sha=ids_sha(ids), n_ids=len(ids), offsets=[im[0] for im in ids.images], grids=[[im[1], im[2]] for im in ids.images],
                     pix_sha=sha(pix), stored=store(a.out, "conv_" + name, pix), keys=[im[3] for im in ids.images])
        except Exception as ex:  # noqa: BLE001
            r["error"] = f"{type(ex).__name__}: {ex}"[:300]
        res["convs"][name] = r
        print(f"ours conv {name:34s} {r.get('error', '') or r['n_ids']}", flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------------------------------- reference
def cmd_ref(a):
    os.environ.setdefault("HF_HOME", "/tmp/hf-visrv")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    from transformers import AutoProcessor
    os.makedirs(a.out, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    decode_impl = "vllm.multimodal.media.image.ImageMediaIO.load_bytes (image_mode RGB, pil backend)"
    try:
        from vllm.multimodal.media.image import ImageMediaIO
        mio = ImageMediaIO(image_mode="RGB")

        def decode(b):
            r = mio.load_bytes(b)
            return getattr(r, "media", r)
    except Exception as ex:  # noqa: BLE001
        print("vllm ImageMediaIO not importable:", type(ex).__name__, ex, file=sys.stderr)
        decode_impl = f"FALLBACK (vllm import failed: {type(ex).__name__}): the copy of vllm's decode in server.vision_q4m"
        sys.path.insert(0, os.environ.get("SRC", "/src"))
        from server import vision_q4m as v
        lim = v.VisionLimits(max_bytes=1 << 30, max_source_pixels=0)

        def decode(b):
            return v.decode_image(b, lim)
    res = {"label": "reference", "decode_impl": decode_impl, "versions": versions(), "images": {}, "convs": {}}
    man, data = load_manifest(a.dir)
    pils = {}
    for m in man:
        n = m["name"]
        r = {"cls": m["cls"]}
        t0 = time.time()
        try:
            pil = decode(data[n])
            r["rgb_sha"] = sha(np.array(pil))
            r["size"] = list(pil.size)
            out = proc(input_ids=[[VS, PAD, VE]], images=[pil], return_tensors="pt")
            pv = out["pixel_values"].numpy()
            thw = out["image_grid_thw"].tolist()
            ids = out["input_ids"][0].tolist()
            r.update(grid=thw[0][1:], thw=thw[0], pix_sha=sha(pv), stored=store(a.out, "pix_" + n, pv), dtype=str(pv.dtype), shape=list(pv.shape),
                     n_tokens=ids.count(PAD), ids_sha=ids_sha(ids))
            if pv.nbytes < (96 << 20):
                pils[n] = pil
            del pv
        except Exception as ex:  # noqa: BLE001
            r["error"] = f"{type(ex).__name__}: {ex}"[:300]
        r["ms"] = round((time.time() - t0) * 1000)
        res["images"][n] = r
        print(f"ref  {n:36s} {r.get('error', '')[:70] or r['grid']}", flush=True)
    for name, spec, kw, tl in CONVS:
        r = {}
        try:
            msgs = conv_messages(spec, lambda n: {"type": "image", "image": pils[n]}, lambda s: {"type": "text", "text": s})
            out = proc.apply_chat_template(msgs, tools=TOOLS if tl else None, tokenize=True, return_dict=True, add_generation_prompt=True,
                                           return_tensors="pt", **kw)
            ids = out["input_ids"][0].tolist()
            pv = out["pixel_values"].numpy()
            offs, i = [], 0
            while i < len(ids):
                if ids[i] == PAD:
                    offs.append(i)
                    while i < len(ids) and ids[i] == PAD:
                        i += 1
                else:
                    i += 1
            r.update(ids_sha=ids_sha(ids), n_ids=len(ids), offsets=offs, grids=[t[1:] for t in out["image_grid_thw"].tolist()], pix_sha=sha(pv),
                     stored=store(a.out, "conv_" + name, pv))
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            r["error"] = f"{type(ex).__name__}: {ex}"[:300]
        res["convs"][name] = r
        print(f"ref  conv {name:34s} {r.get('error', '') or r['n_ids']}", flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------------------------------- compare
def maxdiff(da, db, key):
    pa, pb = os.path.join(da, key + ".npy"), os.path.join(db, key + ".npy")
    if os.path.exists(pa) and os.path.exists(pb):
        x, y = np.load(pa), np.load(pb)
        if x.shape != y.shape:
            return f"shape {x.shape} vs {y.shape}"
        return f"{float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()):.3g}" if x.size else "0"
    return "n/a (hash only)"


def cmd_compare(a):
    A = json.load(open(os.path.join(a.a, "result.json")))
    B = json.load(open(os.path.join(a.b, "result.json")))
    print(f"A = {A['label']}: {A['versions']}\nB = {B['label']}: {B['versions']}\nB decode: {B.get('decode_impl', '-')}\n")
    rows, bad = [], 0
    for n, ra in A["images"].items():
        rb = B["images"].get(n)
        if rb is None:
            continue
        if "error" in ra or "error" in rb:
            ok = "error" in ra and "error" in rb
            rows.append((n, ra["cls"], "-", "-", "-", "both refuse" if ok else f"A: {ra.get('error', 'ok')[:40]} / B: {rb.get('error', 'ok')[:40]}", ok))
            bad += not ok
            continue
        rgb = ra["rgb_sha"] == rb["rgb_sha"]
        grid = ra["grid"] == rb["grid"] and ra["n_tokens"] == rb["n_tokens"] and ra["ids_sha"] == rb["ids_sha"]
        same = ra["pix_sha"] == rb["pix_sha"]
        ok = rgb and grid and same
        bad += not ok
        rows.append((n, ra["cls"], f"{ra['size'][0]}x{ra['size'][1]}", f"{ra['grid'][0]}x{ra['grid'][1]} / {ra['n_tokens']}", "equal" if rgb else "DIFF",
                     "0 (bit-exact)" if same else "DIFF max " + maxdiff(a.a, a.b, "pix_" + n), ok))
    print("| image | class | decoded WxH | grid / tokens | decoded RGB | pixel_values max abs diff | ok |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r[:6]) + f" | {'yes' if r[6] else 'NO'} |")
    print()
    for n, ca in A["convs"].items():
        cb = B["convs"].get(n, {})
        if "error" in ca or "error" in cb:
            ok = False
            print(f"conv {n}: A {ca.get('error', 'ok')} / B {cb.get('error', 'ok')}")
        else:
            si, sp = ca["ids_sha"] == cb["ids_sha"], ca["pix_sha"] == cb["pix_sha"]
            so, sg = ca["offsets"] == cb["offsets"], ca["grids"] == cb["grids"]
            ok = si and sp and so and sg
            print(f"conv {n:34s} ids {'equal' if si else 'DIFF'} ({ca['n_ids']} vs {cb['n_ids']})  pixels {'bit-exact' if sp else 'DIFF'}  "
                  f"offsets {'equal' if so else 'DIFF'}  grids {'equal' if sg else 'DIFF'}")
        bad += not ok
    print(f"\n{sum(r[6] for r in rows)}/{len(rows)} images and {len(A['convs'])} conversations compared: "
          f"{'ALL BIT-EXACT' if not bad else str(bad) + ' MISMATCH(ES)'}")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen")
    g.add_argument("dir")
    for nme in ("ours", "ref"):
        p = sp.add_parser(nme)
        p.add_argument("dir")
        p.add_argument("out")
        p.add_argument("--model", default="/model")
        p.add_argument("--label", default=nme)
    c = sp.add_parser("compare")
    c.add_argument("dir")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    {"gen": cmd_gen, "ours": cmd_ours, "ref": cmd_ref, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
