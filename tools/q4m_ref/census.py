#!/usr/bin/env python3
"""Q0 census: LIL safetensors headers vs the schema derived from config.json (plan Appendix A) + section 4.2 step 1.

usage: census.py MODEL_DIR [--out build/q4m/census.json]
Checks: exact name set (zero missing / unexpected besides model.visual.*), dtype, shape, byte count per tensor, shard
file sizes, index weight_map consistency, group byte totals, gate/up/down weight_scale_2 + input_scale equality over all
experts (gate==up), k_scale / v_scale values, PLE weight_scale, PLE hash buffers vs a pure-Python port of HF-moe.
"""
import json
import os
import struct
import sys
import mmap
import collections
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schema

GIB = 1 << 30
APP_A_GIB = {"experts": 16.88, "other_main": 4.11, "mtp": 1.60, "ple": 19.07}
KS = [0.01925, 0.01869, 0.02079, 0.02414, 0.04102, 0.02804, 0.03083, 0.02567, 0.02553, 0.02706]
VS = [0.01681, 0.02372, 0.19531, 0.09208, 0.13560, 0.18862, 0.18304, 0.08650, 0.06083, 0.04632]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = schema.load_cfg(a.model)
    exp = schema.expected(cfg)
    hdr, idx = schema.read_headers(a.model)
    fails = []
    # tensor sets
    non_vis = {k for k in hdr if not k.startswith("model.visual.")}
    missing = sorted(set(exp) - set(hdr))
    unexpected = sorted(non_vis - set(exp))
    if missing:
        fails.append(f"missing {len(missing)}: {missing[:5]}")
    if unexpected:
        fails.append(f"unexpected {len(unexpected)}: {unexpected[:5]}")
    bad = 0
    grp_bytes = collections.Counter()
    for k, (dt, shp, grp) in exp.items():
        if k not in hdr:
            continue
        hd, hs, f, off, nb = hdr[k]
        want = schema.DT_BYTES[dt]
        for d in shp:
            want *= d
        if hd != dt or hs != shp or nb != want:
            bad += 1
            if bad <= 5:
                fails.append(f"{k}: file {hd}{hs} {nb}B vs expected {dt}{shp} {want}B")
        grp_bytes[grp] += nb
    grp_bytes["vision"] = sum(hdr[k][4] for k in hdr if k.startswith("model.visual."))
    # index consistency
    wm = idx["weight_map"]
    if set(wm) != set(hdr):
        fails.append("index weight_map keys != union of shard headers")
    for k, f in wm.items():
        if k in hdr and hdr[k][2] != f:
            fails.append(f"index maps {k} to {f} but it is in {hdr[k][2]}")
            break
    # file sizes: header end == file size
    for f in sorted(set(wm.values())):
        sz = os.path.getsize(os.path.join(a.model, f))
        end = max(v[3] + v[4] for v in hdr.values() if v[2] == f)
        if sz != end:
            fails.append(f"{f}: file size {sz} != end of last tensor {end}")
    # scalars through mmap
    mm = {}

    def scalar(k, fmt="<f"):
        dt, shp, f, off, nb = hdr[k]
        if f not in mm:
            fh = open(os.path.join(a.model, f), "rb")
            mm[f] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        return struct.unpack(fmt, mm[f][off:off + schema.DT_BYTES[dt]])[0]

    t = cfg["text_config"]
    E = t["num_experts"]
    mism = 0
    ws2_range = [1e9, -1e9]
    is_range = [1e9, -1e9]
    for L in range(t["num_hidden_layers"]):
        for e in range(E):
            p = f"{schema.P}layers.{L}.mlp.experts.{e}."
            g = (scalar(p + "gate_proj.weight_scale_2"), scalar(p + "gate_proj.input_scale"))
            u = (scalar(p + "up_proj.weight_scale_2"), scalar(p + "up_proj.input_scale"))
            if g != u:
                mism += 1
            for v in (g[0], scalar(p + "down_proj.weight_scale_2")):
                ws2_range = [min(ws2_range[0], v), max(ws2_range[1], v)]
            for v in (g[1], scalar(p + "down_proj.input_scale")):
                is_range = [min(is_range[0], v), max(is_range[1], v)]
    if mism:
        fails.append(f"gate/up weight_scale_2|input_scale differ in {mism} experts")
    qsa = [i for i in range(t["num_hidden_layers"]) if t["layer_types"][i] == "full_attention"]
    ks = [scalar(f"{schema.P}layers.{i}.self_attn.k_proj.k_scale") for i in qsa]
    vs = [scalar(f"{schema.P}layers.{i}.self_attn.v_proj.v_scale") for i in qsa]
    for got, ref, nm in ((ks, KS, "k_scale"), (vs, VS, "v_scale")):
        if any(abs(g - r) > 6e-6 for g, r in zip(got, ref)):
            fails.append(f"{nm} differs from Appendix A: {got}")
    pl = f"{schema.P}layers.1.ple.ple_embedding."
    wsc = scalar(pl + "ngram_embedding.weight_scale", "<H")
    wsc_f = struct.unpack("<f", struct.pack("<I", wsc << 16))[0]
    if abs(wsc_f - 0.005126953) > 1e-9:
        fails.append(f"PLE weight_scale {wsc_f}")
    # PLE hash buffers vs HF-moe port
    def ints(k, n):
        dt, shp, f, off, nb = hdr[k]
        fh = open(os.path.join(a.model, f), "rb")
        fh.seek(off)
        return list(struct.unpack(f"<{n}q", fh.read(8 * n)))

    mult = ints(pl + "layer_multipliers", 3)
    offs = ints(pl + "ngram_heads_offsets", 16)
    sizes = ints(pl + "ngram_heads_vocab_sizes", 16)
    hf_ok = hf_check(t, mult, offs, sizes)
    if hf_ok is not True:
        fails.append("PLE hash buffers: " + hf_ok)
    # PLE rows: shard sizes cover offsets
    rows = 128 * 1250028
    if offs[-1] + sizes[-1] > rows:
        fails.append("PLE head offsets exceed table rows")
    res = {
        "tensors_total": len(hdr),
        "tensors_expected": len(exp),
        "visual_tensors": len(hdr) - len(non_vis),
        "bytes_gib": {k: round(v / GIB, 3) for k, v in grp_bytes.items()},
        "total_bytes_in_headers": sum(v[4] for v in hdr.values()),
        "index_total_size": idx["metadata"]["total_size"],
        "ws2_range": ws2_range,
        "input_scale_range": is_range,
        "k_scale": ks,
        "v_scale": vs,
        "ple_weight_scale": wsc_f,
        "ple_rows": rows,
        "hash_multipliers": mult,
        "hash_offsets": offs,
        "hash_sizes": sizes,
        "fails": fails,
    }
    for g, ref in APP_A_GIB.items():  # Appendix A "other main" includes the PLE projections / buffers
        got = grp_bytes[g] + (grp_bytes["ple_proj"] if g == "other_main" else 0)
        if abs(got / GIB - ref) > 0.01:
            fails.append(f"group {g}: {got / GIB:.3f} GiB vs Appendix A {ref}")
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    if fails:
        print("CENSUS FAIL", *fails, sep="\n  ")
        sys.exit(1)
    print("CENSUS PASS")


def hf_check(t, mult, offs, sizes):
    """Pure-Python port of HF-moe ngram buffer construction, cross-checked in tools/q4m_ref/ple_hash_port.py."""
    try:
        import ple_hash_port
    except Exception as e:  # noqa
        return f"ple_hash_port import failed: {e}"
    return ple_hash_port.check(t, mult, offs, sizes)


if __name__ == "__main__":
    main()
