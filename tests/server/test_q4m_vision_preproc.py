"""Image input of qwen4_moe, preprocessing (server/vision_q4m.py): decode like vLLM's media loader, preprocess like the checkpoint's Qwen2VLImageProcessor.
The bit-exact comparison with the reference processor is tools/q4m_vision/preproc_gate.py (needs the reference image); these tests pin the behaviour
on CPU with an independent re-computation of the layout. Run: tools/eval/layer_diff/run.sh pycpu -m pytest -q tests/server/test_q4m_vision_preproc.py"""
import io
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PIL_Image = pytest.importorskip("PIL.Image")
from PIL import Image  # noqa: E402

from server import vision_q4m as v  # noqa: E402
from server.vision_q4m import ImageError, VisionLimits, VisionService  # noqa: E402


@pytest.fixture(scope="module")
def pc(q4m_dir):
    if not os.path.exists(os.path.join(q4m_dir, "preprocessor_config.json")):
        pytest.skip("no preprocessor_config.json in the q4m model directory")
    return v.load_proc_config(q4m_dir)


def enc(im, fmt="PNG", **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def rnd(w, h, seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def test_checkpoint_config(pc):
    assert (pc.shortest_edge, pc.longest_edge, pc.patch_size, pc.temporal_patch_size, pc.merge_size) == (65536, 16777216, 16, 2, 2)
    assert pc.image_mean == (0.5, 0.5, 0.5) and pc.image_std == (0.5, 0.5, 0.5) and pc.factor == 32
    assert pc.rescale_factor == 1 / 255


def _cfg_dir(tmp_path, q4m_dir, **edit):
    c = json.load(open(os.path.join(q4m_dir, "preprocessor_config.json")))
    for k, val in edit.items():
        if val is None:
            c.pop(k, None)
        else:
            c[k] = val
    d = tmp_path / "m"
    d.mkdir(exist_ok=True)
    (d / "preprocessor_config.json").write_text(json.dumps(c))
    return str(d)


def test_unsupported_configs_are_refused(tmp_path, q4m_dir, pc):
    for edit, why in [(dict(patch_size=14), "patch_size"), (dict(merge_size=1), "merge_size"), (dict(temporal_patch_size=1), "temporal_patch_size"),
                      (dict(do_resize=False), "do_resize"), (dict(resample=2), "resample"), (dict(do_normalize=False), "do_normalize"),
                      (dict(min_pixels=10), "does not implement"), (dict(image_processor_type="Other"), "image_processor_type"),
                      (dict(size={"height": 5, "width": 5}), "size"), (dict(image_std=[0, 1, 1]), "zero"), (dict(image_mean=[0.5]), "image_mean")]:
        with pytest.raises(ValueError, match=why):
            v.load_proc_config(_cfg_dir(tmp_path, q4m_dir, **edit))
    with pytest.raises(ValueError, match="no preprocessor_config.json"):
        v.load_proc_config(str(tmp_path / "nowhere"))
    svc = VisionService(_cfg_dir(tmp_path, q4m_dir, patch_size=14))  # the service degrades: images are refused with the reason, text is not affected
    assert svc.pc is None and "patch_size" in svc.refusal() and not svc.enabled


def test_max_pixels_lowers_the_budget_only(tmp_path, q4m_dir, pc):
    low = v.load_proc_config(q4m_dir, 1 << 20)
    assert low.longest_edge == 1 << 20 and low.checkpoint_longest_edge == 16777216 and low.shortest_edge == 65536
    assert v.grid_of(4000, 6000, low)[2] <= (1 << 20) // 1024
    assert v.grid_of(4000, 6000, pc)[2] == 208 * 312 // 4
    for bad in (65535, 16777217):
        with pytest.raises(ValueError, match="image-max-pixels"):
            v.load_proc_config(q4m_dir, bad)


def test_smart_resize_vectors(pc):
    f = pc.factor
    assert v.smart_resize(1, 1, f, pc.shortest_edge, pc.longest_edge) == (256, 256)          # below min pixels: scaled up
    assert v.smart_resize(200, 300, f, pc.shortest_edge, pc.longest_edge) == (224, 320)
    assert v.smart_resize(4000, 6000, f, pc.shortest_edge, pc.longest_edge) == (3328, 4992)  # above max pixels: scaled down, floored to 32
    assert v.smart_resize(4096, 4096, f, pc.shortest_edge, pc.longest_edge) == (4096, 4096)  # exactly the budget: untouched
    assert v.smart_resize(100, 5000, f, pc.shortest_edge, pc.longest_edge) == (96, 4992)
    with pytest.raises(ValueError, match="aspect ratio"):
        v.smart_resize(10, 3000, f, pc.shortest_edge, pc.longest_edge)
    assert v.grid_of(1, 1, pc) == (16, 16, 64)
    assert v.grid_of(5000, 25, pc)[:2] == (312, 2)  # ratio exactly 200 passes (the reference raises above 200)
    with pytest.raises(ValueError):
        v.grid_of(5000, 24, pc)


def test_output_contract(pc):
    p = v.preprocess(rnd(300, 200), pc)
    assert isinstance(p.pixels, np.ndarray) and p.pixels.dtype == np.float32 and p.pixels.flags["C_CONTIGUOUS"]
    assert (p.grid_h, p.grid_w) == (14, 20) and p.pixels.shape == (14 * 20, 1536) and p.n_tokens == 14 * 20 // 4 == 70
    assert isinstance(p.key, int) and 0 <= p.key < 2 ** 64
    assert p.src_size == (200, 300) and p.resized == (224, 320)
    q = v.preprocess(rnd(300, 200), pc)
    assert q.key == p.key and np.array_equal(q.pixels, p.pixels)       # deterministic
    assert v.preprocess(rnd(300, 200, seed=1), pc).key != p.key         # a different picture, a different key
    # the grid takes part in the key: the same bytes read as another grid hash differently
    flat = np.ascontiguousarray(p.pixels)
    assert v.pixel_key(flat, 14, 20) != v.pixel_key(flat, 20, 14)
    c = v.preprocess(rnd(300, 200), pc, with_pixels=False)               # token counting: sizes only
    assert (c.grid_h, c.grid_w, c.n_tokens) == (14, 20, 70) and c.pixels.shape[0] == 0


def test_layout_against_a_naive_loop(pc):
    """An image whose size is already on the 32 grid and inside the pixel budget is not resized (tvF.resize to the same size is the identity on uint8);
    the rows must then be the 2x2-merge order of the normalised pixels, the frame repeated twice. Independent of the torch patchify code."""
    h, w = 256, 288
    im = rnd(w, h, seed=3)
    p = v.preprocess(im, pc)
    assert (p.grid_h, p.grid_w) == (16, 18)
    a = np.asarray(im)
    norm = (a.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)  # tvF.normalize with mean = std = 0.5 * 255
    want = np.empty_like(p.pixels)
    gh, gw = 16, 18
    for bi in range(gh // 2):
        for bj in range(gw // 2):
            for mi in range(2):
                for mj in range(2):
                    row = ((bi * (gw // 2) + bj) * 2 + mi) * 2 + mj
                    y0, x0 = (bi * 2 + mi) * 16, (bj * 2 + mj) * 16
                    patch = norm[y0:y0 + 16, x0:x0 + 16, :].transpose(2, 0, 1)  # [C, 16, 16]
                    want[row] = np.stack([patch, patch], axis=1).reshape(-1)    # [C, T=2, 16, 16]: the frame repeated
    assert np.array_equal(p.pixels, want)


def test_threads_do_not_change_the_bits(pc):
    im = rnd(777, 513, seed=4)
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        a = v.preprocess(im, pc).pixels
        torch.set_num_threads(max(2, min(4, os.cpu_count() or 2)))
        b = v.preprocess(im, pc).pixels
    finally:
        torch.set_num_threads(n)
    assert np.array_equal(a, b)


# ---- decode, as vLLM's ImageMediaIO (RGB, white background for transparency)
def dec(im_or_bytes, fmt="PNG", **kw):
    data = im_or_bytes if isinstance(im_or_bytes, bytes) else enc(im_or_bytes, fmt, **kw)
    return v.decode_image(data, VisionLimits(max_source_pixels=0))


def test_decode_modes():
    base = rnd(40, 30, seed=5)
    assert np.array_equal(np.asarray(dec(base)), np.asarray(base))
    a = np.full((30, 40), 128, np.uint8)
    rgba = Image.merge("RGBA", (*base.split(), Image.fromarray(a)))
    out = np.asarray(dec(rgba)).astype(int)
    want = np.asarray(base).astype(int)
    exp = (want * 128 + 255 * 127 + 127) // 255  # Pillow's paste with alpha 128 over white, rounded
    assert np.abs(out - exp).max() <= 1 and out.min() >= 0                  # composited on WHITE, not black
    clear = Image.merge("RGBA", (*base.split(), Image.new("L", base.size, 0)))
    assert (np.asarray(dec(clear)) == 255).all()                            # fully transparent -> white
    assert np.asarray(dec(Image.merge("LA", (base.convert("L"), Image.new("L", base.size, 0))))).min() == 255
    pal = base.quantize(16)
    assert dec(pal).mode == "RGB" and np.array_equal(np.asarray(dec(pal)), np.asarray(pal.convert("RGB")))
    pt = dec(pal, transparency=0)                                           # palette index 0 transparent -> white where it is used
    assert np.asarray(pt).max() == 255
    g = dec(base.convert("L"))
    assert g.mode == "RGB" and (np.asarray(g)[..., 0] == np.asarray(g)[..., 2]).all()
    assert dec(base.convert("CMYK"), "JPEG").mode == "RGB"
    assert dec(base.convert("1")).mode == "RGB"
    i16 = Image.fromarray((np.arange(30 * 40, dtype=np.uint16).reshape(30, 40) * 7))
    assert i16.mode.startswith("I;16") and dec(i16).mode == "RGB"           # 16-bit gray: Pillow's own conversion
    assert dec(base, "BMP").size == (40, 30) and dec(base, "WEBP", lossless=True).size == (40, 30)


def test_decode_exif_orientation_and_first_frame():
    ex = Image.Exif()
    ex[0x0112] = 6                                                          # rotate 90 clockwise to display: 40x30 stored -> 30x40 shown
    im = dec(rnd(40, 30, seed=6), "JPEG", exif=ex.tobytes())
    assert im.size == (30, 40)
    frames = [Image.new("RGB", (20, 10), c) for c in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
    gif = enc(frames[0].quantize(8), "GIF", save_all=True, append_images=[f.quantize(8) for f in frames[1:]], duration=40)
    g = np.asarray(dec(gif))
    assert g.shape == (10, 20, 3) and g[0, 0].tolist() == [255, 0, 0]       # animated: the first frame, as vLLM


def test_decode_errors():
    lim = VisionLimits(max_source_pixels=0)
    good = enc(rnd(50, 50))
    for bad, why in [(good[: len(good) // 2], "truncated"), (b"\x00" * 100, "cannot identify"), (b"<svg xmlns='http://www.w3.org/2000/svg'/>", "cannot identify"),
                     (b"GIF89a" + b"\x00" * 20, "")]:
        with pytest.raises(ImageError, match="Failed to load image"):
            v.decode_image(bad, lim)
    # a format outside the allowlist is not opened even if Pillow knows it
    from PIL import EpsImagePlugin  # noqa: F401
    with pytest.raises(ImageError):
        v.decode_image(b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n", lim)
    assert "EPS" not in v.ALLOWED_IMAGE_FORMATS and "PNG" in v.ALLOWED_IMAGE_FORMATS and len(v.ALLOWED_IMAGE_FORMATS) == 36


def test_source_pixel_limit_is_checked_before_decoding():
    big = enc(Image.new("RGB", (3000, 2000)))
    with pytest.raises(ImageError, match="exceed the maximum of 5000000 pixels") as ei:
        v.decode_image(big, VisionLimits(max_source_pixels=5_000_000))
    assert ei.value.status == 400 and ei.value.code == "image_too_large"
    assert v.decode_image(big, VisionLimits(max_source_pixels=6_000_000)).size == (3000, 2000)


def test_decompression_bomb_guard(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # PIL raises DecompressionBombError above 2x
    with pytest.raises(ImageError, match="Failed to load image"):
        v.decode_image(enc(Image.new("RGB", (100, 100))), VisionLimits(max_source_pixels=0))


def test_service_byte_limit_and_sources(q4m_dir, pc):
    svc = VisionService(q4m_dir, VisionLimits(max_bytes=2000))
    big = enc(rnd(64, 64))
    assert len(big) > 2000
    import base64
    with pytest.raises(ImageError, match="2000 byte limit"):
        svc.load_source("data", "data:image/png;base64," + base64.b64encode(big).decode())
    with pytest.raises(ImageError, match="2000 byte limit"):
        svc.process_bytes(big)
    ok = enc(Image.new("RGB", (4, 4)))
    assert svc.load_source("data", "data:image/png;base64," + base64.b64encode(ok).decode()) == ok
    assert svc.load_source("base64", base64.b64encode(ok).decode()) == ok
    for bad in ("data:image/png,rawtext", "data:image/png;base64,@@@@", "data:image/png;base64,abc"):
        with pytest.raises(ImageError):
            svc.load_source("data", bad)
    with pytest.raises(ImageError, match="--image-fetch"):  # fetching is off by default
        svc.load_source("data", "http://example.com/a.png")
    with pytest.raises(ImageError, match="data: URL"):
        svc.load_source("data", "ftp://example.com/a.png")
    with pytest.raises(ImageError, match="data: URL"):
        svc.load_source("data", "file:///etc/passwd")
    with pytest.raises(ImageError, match="data: URL"):
        svc.load_source("data", "/etc/passwd")


def test_aspect_ratio_is_a_400(pc):
    with pytest.raises(ImageError, match="aspect ratio") as ei:
        v.preprocess(Image.new("RGB", (3000, 10)), pc)
    assert ei.value.status == 400


def test_pixels_equal_hf_processor_when_transformers_is_there(q4m_dir, pc):
    """Same check as the gate on one image, when transformers' own processor class is importable here (the server image has transformers 5.22)."""
    pytest.importorskip("transformers")
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    except Exception:  # noqa: BLE001
        pytest.skip("Qwen2VLImageProcessor not importable")
    ip = Qwen2VLImageProcessor(size={"shortest_edge": 65536, "longest_edge": 16777216}, patch_size=16, temporal_patch_size=2, merge_size=2,
                               image_mean=[0.5] * 3, image_std=[0.5] * 3)
    im = rnd(333, 777, seed=7)
    ref = ip(images=[im], return_tensors="pt")
    p = v.preprocess(im, pc)
    assert ref["image_grid_thw"].tolist() == [[1, p.grid_h, p.grid_w]]
    assert np.array_equal(ref["pixel_values"].numpy(), p.pixels)
