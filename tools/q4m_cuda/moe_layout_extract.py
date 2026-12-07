#!/usr/bin/env python3
"""Dump one layer's routed-expert down_proj (NVFP4 codes + plain E4M3 scales) and the shared down (bf16) from the checkpoint as raw files for moe_layout_bench.
Usage: moe_layout_extract.py <model_dir> <layer> <out_dir>   (writes w2.bin [256][2048][256], s2.bin [256][2048][32], shd.bin [2048][512] bf16)"""
import json, os, struct, sys
model, layer, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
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
pre = f"model.language_model.layers.{layer}.mlp."
with open(os.path.join(out, "w2.bin"), "wb") as fw, open(os.path.join(out, "s2.bin"), "wb") as fs:
    for e in range(256):
        d, t = tensor(pre + f"experts.{e}.down_proj.weight"); assert t["shape"] == [2048, 256] and len(d) == 2048 * 256, t
        fw.write(d)
        d, t = tensor(pre + f"experts.{e}.down_proj.weight_scale"); assert t["shape"] == [2048, 32] and len(d) == 2048 * 32, t
        fs.write(d)
d, t = tensor(pre + "shared_expert.down_proj.weight"); assert len(d) == 2048 * 512 * 2, t
open(os.path.join(out, "shd.bin"), "wb").write(d)
print("ok", layer)
