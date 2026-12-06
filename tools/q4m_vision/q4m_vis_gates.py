#!/usr/bin/env python3
"""Phase V gates of the q4m engine against the vLLM reference dumps of tools/q4m_vision/vllm_ref.py (runs in the build image with _dgxi_q4m on
PYTHONPATH, GPU lock held by the caller). Sections (--sections tower,tf,exact,serve,speed):
  tower  our vision tower on vLLM's own pixel_values vs vLLM's tower output (cos, rel-rms per image; per-block taps where dumped); encode time
  tf     teacher-forced band on image prompts: reference = vLLM cutlass decode top-20; rows vLLM cutlass TF, vLLM auto TF (the band), ours (own tower),
         ours with vLLM's features (text side only); positions == vLLM's mRoPE positions
  exact  spec_generate == prefill + T=1 fast decode with images (greedy, k = 1 / 3 / auto, graphs on)
  serve  ServeEngine, 4 slots: restore == cold (tokens + state digest) with images, follow-up turn, snapshot boundary inside an image, a different
         image of the same size must not hit, per-sequence greedy == solo with mixed image / text neighbours, decode stall of a neighbour during an encode
  speed  encode ms per image size, TTFT and decode tok/s of image prompts through the Runner
usage: q4m_vis_gates.py --ref build/q4m/vis/ref_cutlass --auto build/q4m/vis/ref_auto --out build/q4m/vis/gates.json [--sections ...]"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/src")
import _dgxi_q4m as q  # noqa: E402

IMAGE_PAD, STOP = 248056, [248046, 248044]
RES = {"gates": {}, "info": {}}
FAILS = []


def check(tag, ok, info=""):
    print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
    RES["gates"][tag] = {"ok": bool(ok), "info": info}
    if not ok:
        FAILS.append(tag)


def f32(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def cmp(a_u16, b_u16):
    a, b = f32(a_u16).ravel(), f32(b_u16).ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    rr = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
    return cos, rr


class Case:
    """A reference case: expanded ids, outputs, the images as vLLM's tower saw them (pixel rows, grids) and vLLM's features."""

    def __init__(self, d):
        self.dir = d
        self.t = json.load(open(os.path.join(d, "tokens.json")))
        self.name = self.t["name"]
        self.ids = self.t["input_ids"]
        self.out = self.t["output_ids"]
        self.imgs = []  # (offset, gh, gw (patch grid), pixels f32, vllm feat u16)
        vis = json.load(open(os.path.join(d, "vis.json")))
        runs, i = [], 0
        while i < len(self.ids):
            if self.ids[i] == IMAGE_PAD:
                j = i
                while j < len(self.ids) and self.ids[j] == IMAGE_PAD:
                    j += 1
                runs.append((i, j - i))
                i = j
            else:
                i += 1
        k = 0
        for ci, c in enumerate(vis):
            pv = np.load(os.path.join(d, f"vis{ci}_pv.npy")).astype(np.float32)
            if "uint8" in c.get("pv_dtype", ""):
                # the image normalises on the device (FusedMMInputNorm, uint8 patches in); the processor's CPU formula (x - 127.5) / 127.5 in fp32 gives the
                # same bf16 values for all 256 inputs (checked: 0 of 256 differ from the fused multiply-add form, 1 of 256 by one ulp from the unfused form)
                pv = ((pv - np.float32(127.5)) / np.float32(127.5)).astype(np.float32)
            out = np.load(os.path.join(d, f"vis{ci}_out.npy"))
            r0 = o0 = 0
            for (t, h, w) in c["grid"]:
                assert t == 1
                n = h * w
                off, cnt = runs[k]
                assert cnt == n // 4, (self.name, cnt, n)
                self.imgs.append((off, h, w, np.ascontiguousarray(pv[r0:r0 + n]), np.ascontiguousarray(out[o0:o0 + n // 4])))
                r0 += n
                o0 += n // 4
                k += 1
        assert k == len(runs), (self.name, k, len(runs))

    def key(self, i):
        off, h, w, pv, _ = self.imgs[i]
        return int.from_bytes(hashlib.blake2b(pv.tobytes() + bytes([h & 255, h >> 8, w & 255, w >> 8]), digest_size=8).digest(), "little")

    def serve_images(self):
        return [(off, h, w, self.key(i), pv) for i, (off, h, w, pv, _) in enumerate(self.imgs)]


def load_cases(ref, names=None):
    out = []
    for n in sorted(os.listdir(ref)):
        if os.path.exists(os.path.join(ref, n, "tokens.json")) and (names is None or n in names or any(n.startswith(p) for p in names)):
            out.append(Case(os.path.join(ref, n)))
    return out


# ------------------------------------------------------------------------------------------------ tower
def sec_tower(eng, cases):
    rows, worst_cos, worst_rr = [], 1.0, 0.0
    for c in cases:
        for i, (off, h, w, pv, vout) in enumerate(c.imgs):
            feat, info, taps = eng.vision_encode(pv, h, w, tap=True)
            cos, rr = cmp(feat, vout)
            row = dict(case=c.name, img=i, grid=[h, w], tokens=h * w // 4, cos=cos, rel_rms=rr)
            blk = {}
            for name in ["embed"] + [f"block{b}" for b in range(27)]:
                f = os.path.join(c.dir, f"vis0_{name}.npy")
                if i == 0 and len(c.imgs) == 1 and os.path.exists(f) and name in taps:
                    blk[name] = cmp(taps[name], np.load(f))[1]
            if blk:
                row["block_rel_rms"] = blk
            ms = []
            for _ in range(3):
                _, inf, _ = eng.vision_encode(pv, h, w)
                ms.append(inf["gpu_ms"])
            row["encode_ms"] = float(np.median(ms))
            rows.append(row)
            worst_cos, worst_rr = min(worst_cos, cos), max(worst_rr, rr)
            print("tower", c.name, i, f"grid {h}x{w} tokens {h * w // 4} cos {cos:.6f} rr {rr:.3e} encode {row['encode_ms']:.1f} ms",
                  ("blocks " + " ".join(f"{k}:{v:.1e}" for k, v in list(blk.items())[:3] + list(blk.items())[-2:])) if blk else "", flush=True)
    RES["tower"] = rows
    check("V-tower: cos >= 0.999 and rel-rms <= 2e-2 on every image", worst_cos >= 0.999 and worst_rr <= 2e-2,
          f"{len(rows)} images, min cos {worst_cos:.6f}, max rel-rms {worst_rr:.3e}")


# ------------------------------------------------------------------------------------------------ towerref
def sec_towerref(eng, cases, model_dir):
    """Our kernels, vLLM's output and a PyTorch bf16 forward against the fp32 PyTorch forward of the same weights: is our distance to vLLM a difference of
    arithmetic (then we sit about as far from fp32 as vLLM does) or an error (then a block stands out)?"""
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vit_ref

    W = vit_ref.load_visual(model_dir)

    def rr(a, b):
        a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))

    rows = []
    for c in cases:
        off, h, w, pv, vout = c.imgs[0]
        feat, info, taps = eng.vision_encode(pv, h, w, tap=True)
        tpv = torch.from_numpy(pv).cuda()
        t32, t16, t16m = {}, {}, {}
        vit_ref.vit_forward(W, tpv, h, w, torch.float32, taps=t32)
        vit_ref.vit_forward(W, tpv, h, w, torch.bfloat16, taps=t16)
        vit_ref.vit_forward(W, tpv, h, w, torch.bfloat16, taps=t16m, sdpa=False)
        f = lambda t: t.float().cpu().numpy().astype(np.float64)  # noqa: E731
        ref = f(t32["out"])
        row = dict(case=c.name, grid=[h, w], out=dict(ours_vs_f32=rr(f32(feat), ref), vllm_vs_f32=rr(f32(vout), ref), torch_bf16_vs_f32=rr(f(t16["out"]), ref),
                                                      torch_bf16_fp32attn_vs_f32=rr(f(t16m["out"]), ref), ours_vs_vllm=rr(f32(feat), f32(vout)),
                                                      torch_bf16_vs_vllm=rr(f(t16["out"]), f32(vout))), blocks={})
        for name in ["embed", "pos"] + [f"block{b}" for b in range(27)]:
            if name in taps:
                row["blocks"][name] = dict(ours=rr(f32(taps[name]), f(t32[name])), torch_bf16=rr(f(t16[name]), f(t32[name])))
        rows.append(row)
        print("towerref", c.name, json.dumps(row["out"]), flush=True)
        print("   blocks ours/torch_bf16 vs f32:", " ".join(f"{k}:{v['ours']:.1e}/{v['torch_bf16']:.1e}" for k, v in row["blocks"].items()), flush=True)
    RES["towerref"] = rows
    worst = max(r["out"]["ours_vs_f32"] / max(r["out"]["vllm_vs_f32"], 1e-12) for r in rows)
    check("V-tower (band): our distance to the fp32 forward <= 1.25 x vLLM's own distance to it, every image", worst <= 1.25,
          f"{len(rows)} images, worst ratio {worst:.3f}; " + " ".join(f"{r['case']}:{r['out']['ours_vs_f32']:.2e}/{r['out']['vllm_vs_f32']:.2e}" for r in rows))
    del W
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ tf
def metrics(ref_top, ref_tok, x_top, x_lp, x_default):
    ids = [int(i) for i, _ in ref_top]
    pc = np.exp(np.array([lp for _, lp in ref_top], dtype=np.float64))
    pc /= pc.sum()
    lx = np.array([x_lp.get(i, x_default) for i in ids], dtype=np.float64)
    px = np.exp(lx)
    px /= px.sum()
    kl = float(np.sum(pc * (np.log(pc) - np.log(px))))
    d_lp = abs(x_lp.get(ref_tok, x_default) - dict((int(i), lp) for i, lp in ref_top)[ref_tok])
    return int(x_top == ids[0]), d_lp, kl


def summarize(per):
    allm = [m for v in per.values() for m in v]
    dl = np.array([m[1] for m in allm])
    kl = np.array([m[2] for m in allm])
    return dict(steps=len(allm), top1=float(np.mean([m[0] for m in allm])), mean_abs_dlp=float(dl.mean()), p95_abs_dlp=float(np.percentile(dl, 95)),
                mean_kl=float(kl.mean()), p95_kl=float(np.percentile(kl, 95)), max_kl=float(kl.max()))


def n_steps(c):
    e = c.t.get("first_eos_index")
    return len(c.out) if e is None else min(len(c.out), e + 1)


def seq_images(eng, c, vllm_feat):
    imgs = []
    for (off, h, w, pv, vout) in c.imgs:
        feat = vout if vllm_feat else eng.vision_encode(pv, h, w)[0]
        imgs.append((off, h // 2, w // 2, np.ascontiguousarray(feat)))
    return imgs


def tf_ours(eng, c, vllm_feat, chunk=8192):
    n = n_steps(c)
    ids = np.array(c.ids + c.out[:n], dtype=np.int64)
    eng.reset()
    eng.mtp_reset()
    eng.vis_seq_set(seq_images(eng, c, vllm_feat), len(ids))
    h, _ = eng.prefill(ids, 0, chunk, n + 1)
    lg = f32(eng.logits(np.ascontiguousarray(h[:n]))).reshape(n, -1)
    lg = lg - lg.max(-1, keepdims=True)
    lsm = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
    ms = []
    for j in range(n):
        top = int(lsm[j].argmax())
        ids20 = [int(i) for i, _ in c.t["top20_per_step"][j]]
        lp = {i: float(lsm[j, i]) for i in set(ids20 + [c.out[j], top])}
        ms.append(metrics(c.t["top20_per_step"][j], c.out[j], top, lp, -1e9))
    return ms


def sec_tf(eng, cases, ref, auto):
    res = {}
    for name, path in (("vllm_cutlass_tf", os.path.join(ref, "tf.json")), ("vllm_auto_tf", os.path.join(auto, "tf.json") if auto else "")):
        if not path or not os.path.exists(path):
            continue
        d = json.load(open(path))
        per = {}
        for c in cases:
            if c.name not in d:
                continue
            ms = []
            for j, st in enumerate(d[c.name][:n_steps(c)]):
                lp = {int(k): v for k, v in st["lp"].items()}
                ms.append(metrics(c.t["top20_per_step"][j], c.out[j], st["top"][0], lp, min(lp.values()) - 1.0))
            per[c.name] = ms
        res[name] = dict(summary=summarize(per), per_prompt={p: summarize({p: v}) for p, v in per.items()})
        print(name, json.dumps(res[name]["summary"]), flush=True)
    pos_ok, pos_n = True, 0
    for label, vf in (("ours", False), ("ours_vllm_features", True)):
        per = {}
        for c in cases:
            per[c.name] = tf_ours(eng, c, vf)
            if not vf:
                pf = os.path.join(c.dir, "positions.npy")
                if os.path.exists(pf):
                    vp = np.load(pf)
                    vp = vp if vp.ndim == 2 else np.stack([vp] * 3)
                    op = eng.vis_positions()
                    T = min(vp.shape[1], op.shape[0], len(c.ids))
                    same = bool((vp[:, :T].T == op[:T]).all())
                    pos_ok, pos_n = pos_ok and same, pos_n + 1
                    if not same:
                        bad = int(np.argmax((vp[:, :T].T != op[:T]).any(-1)))
                        print("positions differ", c.name, "first row", bad, vp[:, bad], op[bad], flush=True)
        res[label] = dict(summary=summarize(per), per_prompt={p: summarize({p: v}) for p, v in per.items()})
        print(label, json.dumps(res[label]["summary"]), flush=True)
    RES["tf"] = res
    check("V-pos: mRoPE positions of every image prompt == vLLM's", pos_ok and pos_n > 0, f"{pos_n} prompts compared")
    if "vllm_auto_tf" in res and "vllm_cutlass_tf" in res:
        a, cu, o = res["vllm_auto_tf"]["summary"], res["vllm_cutlass_tf"]["summary"], res["ours"]["summary"]
        lo_t1 = min(a["top1"], cu["top1"]) - 0.01
        hi_dlp = max(a["mean_abs_dlp"], cu["mean_abs_dlp"]) + 0.02
        check("V-tf: ours inside the vLLM cutlass / auto spread (+0.01 top-1, +0.02 mean |dlp|)", o["top1"] >= lo_t1 and o["mean_abs_dlp"] <= hi_dlp,
              f"ours top1 {o['top1']:.4f} dlp {o['mean_abs_dlp']:.4f} kl {o['mean_kl']:.4f} | cutlass {cu['top1']:.4f} {cu['mean_abs_dlp']:.4f} {cu['mean_kl']:.4f} | "
              f"auto {a['top1']:.4f} {a['mean_abs_dlp']:.4f} {a['mean_kl']:.4f} | limits top1 >= {lo_t1:.4f}, dlp <= {hi_dlp:.4f}")


# ------------------------------------------------------------------------------------------------ exact
def gen_fast(eng, c, n, imgs, graph=True, chunk=1024):
    ids = c.ids
    eng.reset()
    eng.mtp_reset()
    eng.vis_seq_set(imgs, len(ids))
    h = None
    for c0 in range(0, len(ids), chunk):
        h, _ = eng.prefill(np.array(ids[c0:c0 + chunk], dtype=np.int64), -1, chunk, 1)
    tok0 = int(eng.argmax_logits(np.ascontiguousarray(h[-1:]))[0])
    eng.set_pdl(False)
    eng.fast_begin(False)
    return [tok0] + [int(x) for x in eng.fast_generate(tok0, n - 1, graph)]


def sec_exact(eng, cases, n=48):
    ok_all, info = True, []
    for c in cases:
        imgs = seq_images(eng, c, False)
        ref = gen_fast(eng, c, n, imgs)
        for k in (1, 3, -1):
            eng.set_images(imgs)
            out = [int(x) for x in eng.spec_generate(np.array(c.ids, dtype=np.int64), k, 0.0 if k > 0 else -1.0, True, True, n, [], 1024)]
            same = out == ref
            ok_all = ok_all and same
            info.append(f"{c.name}/k{k}:{'==' if same else 'DIFF@' + str(next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), min(len(out), len(ref))))}")
        # a text-only sequence right after an image sequence on the same engine must be the text result of a fresh state (no stale positions)
    check("V-exact: spec_generate == T=1 fast decode with images (greedy, k 1 / 3 / auto)", ok_all, " ".join(info))


# ------------------------------------------------------------------------------------------------ serve
class Env:
    def __init__(self, eng):
        self.eng = eng

    def start(self, ids, n, images=None, **kw):
        if images:
            kw["images"] = images
        return self.eng.start(np.asarray(ids, np.int32), n, STOP, spec=True, spec_k=-1, **kw)

    def wait(self, s, stamps=None):
        toks, t0 = [], time.time()
        while True:
            out, st = s.poll(50 if stamps is not None else 200)
            if len(out) and stamps is not None:
                stamps.append((time.time(), len(out)))
            toks += [int(x) for x in out]
            if st == 2:
                break
        stt = s.stats()
        return {"toks": toks, "st": stt, "fin": s.finish_reason, "err": s.error, "wall": time.time() - t0, "cached": stt["cached_tokens"],
                "digest": stt.get("digest")}

    def run(self, ids, n, images=None, **kw):
        return self.wait(self.start(ids, n, images, **kw))


def sline(r):
    s = r["st"]
    return (f"P={s['prompt_tokens']} cached={s['cached_tokens']} img={s['images']}/{s['images_encoded']} vis={s['vision_ms']:.0f}ms ttft={s['ttft_ms']:.0f}ms "
            f"prefill={s['prefill_ms']:.0f}ms n={len(r['toks'])}")


def sec_serve(env, by, tok):
    T = lambda s: [int(x) for x in tok.encode_chat(s)]  # noqa: E731
    GEN, END = T("<|im_start|>assistant\n<think></think>"), T("<|im_end|>\n")

    def eq_cold(tag, ids, imgs, n, min_cached, enc=None):
        rc = env.run(ids, n, imgs, digest=True)
        rcold = env.run(ids, n, imgs, digest=True, use_cache=False)
        ok = (rc["toks"] == rcold["toks"] and rc["digest"] == rcold["digest"] and rc["err"] == "" and rcold["err"] == "" and rcold["cached"] == 0 and
              rc["cached"] >= min_cached and len(rc["toks"]) > 0 and (enc is None or rc["st"]["images_encoded"] == enc))
        check(tag, ok, f"{sline(rc)} | cold {sline(rcold)} digest {'==' if rc['digest'] == rcold['digest'] else '!='} tokens {'==' if rc['toks'] == rcold['toks'] else '!='}")
        return rc

    env.eng.cache_clear()
    # S1: the same image prompt again: restored from the end-of-prompt snapshot
    c4 = by["tf4"]
    r0 = env.run(c4.ids, 32, c4.serve_images(), digest=True)
    snap = (len(c4.ids) - 1) // 1024 * 1024
    check("V-serve S0: cold image prompt runs", r0["err"] == "" and r0["cached"] == 0 and r0["st"]["images_encoded"] == 1, sline(r0))
    eq_cold("V-serve S1: restore == cold (same image prompt, tokens + digest)", c4.ids, c4.serve_images(), 32, snap)
    # S2: follow-up turn of the conversation (the image lies in the restored prefix)
    ids2 = c4.ids + [t for t in r0["toks"] if t not in STOP] + END + T("<|im_start|>user\nAnd which colours do you see?") + END + GEN
    eq_cold("V-serve S2: follow-up turn restore == cold", ids2, c4.serve_images(), 32, snap)
    # S3: a different image of the same size at the same place must not reuse the rows of the first one
    c7 = by.get("tower07")
    if c7 is not None and c7.imgs[0][1:3] == c4.imgs[0][1:3]:
        off = c4.imgs[0][0]
        other = [(off, c7.imgs[0][1], c7.imgs[0][2], c7.key(0), c7.imgs[0][3])]
        r3 = env.run(c4.ids, 32, other, digest=True)
        r3c = env.run(c4.ids, 32, other, digest=True, use_cache=False)
        ok = r3["cached"] <= off // 1024 * 1024 and r3["toks"] == r3c["toks"] and r3["digest"] == r3c["digest"] and r3["digest"] != r0["digest"] and r3["st"]["images_encoded"] == 1
        check("V-serve S3: another image of the same size does not hit the first image's rows; == its own cold run", ok,
              f"image offset {off}, {sline(r3)} | cold {sline(r3c)} | digest vs first image {'differs' if r3['digest'] != r0['digest'] else 'EQUAL'}")
    # S4: a snapshot boundary inside the image (the image is re-encoded, the rows before the boundary are restored)
    c11 = by.get("tower11") or by.get("tower07")
    if c11 is not None:
        env.eng.cache_clear()
        r4 = env.run(c11.ids, 16, c11.serve_images(), digest=True)
        off, h, w = c11.imgs[0][:3]
        snap4 = (len(c11.ids) - 1) // 1024 * 1024
        inside = off < snap4 < off + h * w // 4
        ids4 = c11.ids + [t for t in r4["toks"] if t not in STOP] + END + T("<|im_start|>user\nDescribe the background.") + END + GEN
        r = eq_cold("V-serve S4: restore at a boundary inside the image == cold", ids4, c11.serve_images(), 24, snap4, enc=1 if inside else None)
        RES["info"]["S4"] = dict(image_rows=[off, off + h * w // 4], snapshot=snap4, inside=inside, cached=r["cached"])
    # S5: mixed image / text neighbours, greedy, each == its solo run
    env.eng.cache_clear()
    text_a = T("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWrite a limerick about a GPU.<|im_end|>\n") + GEN
    text_b = T("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nExplain what a hash table is in three sentences.<|im_end|>\n") + GEN
    jobs = [("img:tf0", by["tf0"].ids, by["tf0"].serve_images()), ("text:a", text_a, None), ("img:tf3", by["tf3"].ids, by["tf3"].serve_images()), ("text:b", text_b, None)]
    solo = [env.run(ids, 64, im, use_cache=False) for _, ids, im in jobs]
    for rnd, cache in ((0, False), (1, True), (2, True)):
        ss = [env.start(ids, 64, im, use_cache=cache) for _, ids, im in jobs]
        rs = [env.wait(s) for s in ss]
        same = [r["toks"] == so["toks"] and r["err"] == "" for r, so in zip(rs, solo)]
        check(f"V-serve S5.{rnd}: 4 concurrent (2 image, 2 text; cache {'on' if cache else 'off'}) each == solo", all(same),
              " ".join(f"{j[0]}:{'==' if s else 'DIFF'}(peak {r['st']['peak_active']}, cached {r['cached']})" for j, s, r in zip(jobs, same, rs)))
    # S6: a neighbour decodes while a large image is encoded and prefilled: its longest gap between tokens
    big = by.get("tower11") or by.get("tower07") or c4
    long_text = T("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWrite a detailed 400-word essay about rivers.<|im_end|>\n") + GEN
    st_solo = []
    r_solo = env.wait(env.start(long_text, 300, use_cache=False), st_solo)
    st_mix = []
    s1 = env.start(long_text, 300, use_cache=False)
    time.sleep(1.0)
    s2 = env.start(big.ids, 32, big.serve_images(), use_cache=False)
    r_mix = env.wait(s1, st_mix)
    r_img = env.wait(s2)

    def gaps(st):
        g = [b[0] - a[0] for a, b in zip(st, st[1:])]
        return (max(g) if g else 0.0), (float(np.percentile(g, 99)) if g else 0.0)

    g_solo, g_mix = gaps(st_solo), gaps(st_mix)
    RES["info"]["S6"] = dict(image=big.name, image_tokens=r_img["st"]["image_tokens"], vision_ms=r_img["st"]["vision_ms"], vision_steps=r_img["st"]["vision_steps"],
                             img_ttft_ms=r_img["st"]["ttft_ms"], solo_max_gap_ms=g_solo[0] * 1e3, mix_max_gap_ms=g_mix[0] * 1e3, mix_p99_gap_ms=g_mix[1] * 1e3,
                             solo_tok_s=len(r_solo["toks"]) / max(r_solo["st"]["decode_ms"], 1) * 1e3, mix_tok_s=len(r_mix["toks"]) / max(r_mix["st"]["decode_ms"], 1) * 1e3,
                             same_tokens=r_mix["toks"] == r_solo["toks"])
    check("V-serve S6: a decoding neighbour keeps its tokens and stalls < 1 s while an image request is encoded and prefilled",
          r_mix["toks"] == r_solo["toks"] and g_mix[0] < 1.0, json.dumps(RES["info"]["S6"]))


def sec_speed(env, by, tok):
    T = lambda s: [int(x) for x in tok.encode_chat(s)]  # noqa: E731
    rows = []
    env.eng.cache_clear()
    for name in ["tower00", "tower01", "tower02", "tower04", "tower07", "tower11"]:
        c = by.get(name)
        if c is None:
            continue
        r = env.run(c.ids, 128, c.serve_images(), use_cache=False)
        s = r["st"]
        rows.append(dict(case=name, prompt=s["prompt_tokens"], image_tokens=s["image_tokens"], vision_ms=s["vision_ms"], ttft_ms=s["ttft_ms"], prefill_ms=s["prefill_ms"],
                         n=len(r["toks"]), decode_tok_s=(len(r["toks"]) - 1) / max(s["decode_ms"], 1e-9) * 1e3))
        print("speed", json.dumps(rows[-1]), flush=True)
    text = T("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWrite a detailed 300-word essay about rivers.<|im_end|>\n<|im_start|>assistant\n<think></think>")
    for i in range(2):
        r = env.run(text, 256, use_cache=False)
        s = r["st"]
        rows.append(dict(case="text", prompt=s["prompt_tokens"], ttft_ms=s["ttft_ms"], n=len(r["toks"]), decode_tok_s=(len(r["toks"]) - 1) / max(s["decode_ms"], 1e-9) * 1e3))
        print("speed", json.dumps(rows[-1]), flush=True)
    RES["speed"] = rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--auto", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="tower,towerref,tf,exact,serve,speed")
    ap.add_argument("--towerref-cases", default="tower00,tower01,tf2,tower04,tower07")
    a = ap.parse_args()
    secs = a.sections.split(",")
    cases = load_cases(a.ref)
    by = {c.name: c for c in cases}
    print("cases", [(c.name, len(c.ids), [(i[1], i[2]) for i in c.imgs]) for c in cases], flush=True)
    if any(s in secs for s in ("tower", "towerref", "tf", "exact")):
        eng = q.Engine(a.model, max_seq=8192, arena_mib=2048, ngram={"vision": 1})
        if "tower" in secs:
            sec_tower(eng, cases)
        if "towerref" in secs:
            sec_towerref(eng, [by[n] for n in a.towerref_cases.split(",") if n in by] if a.towerref_cases != "all" else cases, a.model)
        if "tf" in secs:
            sec_tf(eng, cases, a.ref, a.auto)
        if "exact" in secs:
            sec_exact(eng, [by[n] for n in ("tf0", "tf3", "tf4", "tower04") if n in by])
        del eng
    if any(s in secs for s in ("serve", "speed")):
        from server.model_select import make_tok
        tok = make_tok(a.model)
        se = q.ServeEngine.load(a.model, {"max_seq": 32768, "slots": 4, "slot_ctx": 16384, "arena_mib": 1024, "vision": 1})
        se.set_cache_budget(4.0)
        env = Env(se)
        if "serve" in secs:
            sec_serve(env, by, tok)
        if "speed" in secs:
            sec_speed(env, by, tok)
        se.shutdown()
    RES["fails"] = FAILS
    json.dump(RES, open(a.out, "w"), indent=1)
    print("FAILS", FAILS, flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
