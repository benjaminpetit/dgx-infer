#!/usr/bin/env python3
"""Dump the real weights used by tc_rows_bench (row-invariant tensor-core verify kernels prototype) as raw files.
Usage: tc_rows_extract.py <model_dir> <out_dir> [moe_layer=20] [attn_layer=3]
Writes (all raw little-endian, checkpoint byte order):
  w13.bin [256][1024][1024] u8 (gate rows 0..511, up rows 512..1023, the engine's fused order), s13.bin [256][1024][128] e4m3,
  w2.bin [256][2048][256] u8, s2.bin [256][2048][32] e4m3, qs.bin f32[256][4] (the engine's decode_fast.cpp arithmetic),
  shgu.bin bf16 [1024][2048] (shared gate rows then up rows), shd.bin bf16 [2048][512],
  gin.bin / gin_s.bin  GDN in_proj qkv + z (MXFP8, [12288][2048] e4m3, [12288][64] ue8m0),
  gout.bin / gout_s.bin GDN out_proj ([2048][4096], [2048][128]),
  qin.bin / qin_s.bin  attention q + k + v ([9216][2048], [9216][64]), qo.bin / qo_s.bin attention o_proj ([2048][4096], [2048][128]),
  hcd.bin bf16 [260][8192] (input_mix_weight_down rows then block_inject rows), hcu.bin bf16 [8192][256], hcn.bin f32 [8192] (hc_norm)"""
import json, os, struct, sys

model, out = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 20
LA = int(sys.argv[4]) if len(sys.argv) > 4 else 3
os.makedirs(out, exist_ok=True)
idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
hdrs = {}


def tensor(name):
    f = idx[name]
    p = os.path.join(model, f)
    if f not in hdrs:
        with open(p, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdrs[f] = (json.loads(fh.read(n)), 8 + n)
    h, base = hdrs[f]
    t = h[name]
    a, b = t["data_offsets"]
    with open(p, "rb") as fh:
        fh.seek(base + a)
        return fh.read(b - a), t


def f32(name):
    d, t = tensor(name)
    assert t["dtype"] == "F32", t
    return struct.unpack("<f", d)[0]


pre = f"model.language_model.layers.{L}."
m = pre + "mlp."
qs = []
with open(os.path.join(out, "w13.bin"), "wb") as fw, open(os.path.join(out, "s13.bin"), "wb") as fs:
    for e in range(256):
        for nm in ("gate_proj", "up_proj"):
            d, t = tensor(m + f"experts.{e}.{nm}.weight"); assert t["shape"] == [512, 1024], t
            fw.write(d)
            d, t = tensor(m + f"experts.{e}.{nm}.weight_scale"); assert t["shape"] == [512, 128], t
            fs.write(d)
with open(os.path.join(out, "w2.bin"), "wb") as fw, open(os.path.join(out, "s2.bin"), "wb") as fs:
    for e in range(256):
        d, t = tensor(m + f"experts.{e}.down_proj.weight"); assert t["shape"] == [2048, 256], t
        fw.write(d)
        d, t = tensor(m + f"experts.{e}.down_proj.weight_scale"); assert t["shape"] == [2048, 32], t
        fs.write(d)
for e in range(256):  # decode_fast.cpp: h[e*4+0] = 1/in_g, [1] = ws2_g * in_g, [2] = 1/in_d, [3] = ws2_d * in_d (double, then f32)
    b = m + f"experts.{e}."
    in_g, in_d = f32(b + "gate_proj.input_scale"), f32(b + "down_proj.input_scale")
    w_g, w_d = f32(b + "gate_proj.weight_scale_2"), f32(b + "down_proj.weight_scale_2")
    qs += [1.0 / in_g, w_g * in_g, 1.0 / in_d, w_d * in_d]
open(os.path.join(out, "qs.bin"), "wb").write(struct.pack("<%df" % len(qs), *qs))
with open(os.path.join(out, "shgu.bin"), "wb") as fo:
    for nm in ("gate_proj", "up_proj"):
        d, t = tensor(m + f"shared_expert.{nm}.weight"); assert t["shape"] == [512, 2048] and t["dtype"] == "BF16", t
        fo.write(d)
d, t = tensor(m + "shared_expert.down_proj.weight"); assert t["shape"] == [2048, 512], t
open(os.path.join(out, "shd.bin"), "wb").write(d)


def mx(names, fname):
    with open(os.path.join(out, fname + ".bin"), "wb") as fw, open(os.path.join(out, fname + "_s.bin"), "wb") as fs:
        for n in names:
            d, t = tensor(n + ".weight"); assert t["dtype"] == "F8_E4M3", t
            fw.write(d)
            d, t2 = tensor(n + ".weight_scale"); assert t2["dtype"] == "U8" and t2["shape"] == [t["shape"][0], t["shape"][1] // 32], t2
            fs.write(d)


mx([pre + "linear_attn.in_proj_qkv", pre + "linear_attn.in_proj_z"], "gin")
mx([pre + "linear_attn.out_proj"], "gout")
pa = f"model.language_model.layers.{LA}.self_attn."
mx([pa + "q_proj", pa + "k_proj", pa + "v_proj"], "qin")
mx([pa + "o_proj"], "qo")
hc = pre + "attn_hyper_connection."
with open(os.path.join(out, "hcd.bin"), "wb") as fo:
    d, t = tensor(hc + "input_mix_weight_down.weight"); assert t["shape"] == [256, 8192], t
    fo.write(d)
    d, t = tensor(hc + "block_inject_weight.weight"); assert t["shape"] == [4, 8192], t
    fo.write(d)
d, t = tensor(hc + "input_mix_weight_up.weight"); assert t["shape"] == [8192, 256], t
open(os.path.join(out, "hcu.bin"), "wb").write(d)
d, t = tensor(hc + "hc_norm.weight"); assert t["dtype"] == "BF16" and t["shape"] == [8192], t
vals = [struct.unpack("<f", b"\0\0" + d[2 * i:2 * i + 2])[0] for i in range(8192)]
open(os.path.join(out, "hcn.bin"), "wb").write(struct.pack("<8192f", *vals))
print("ok", L, LA)
