#!/usr/bin/env python3
"""Phase V reference runs of the Qwen4 vLLM image on image prompts (runs INSIDE vllm/vllm-openai:qwen4-arm64-cu132, in-process engine, eager).
Modes (one engine load serves all of them):
  --decode SETS   greedy decode (max 48 tokens, logprobs 20) of every case of the sets; saves the expanded prompt ids, the output ids and the top-20 per
                  step, the model's positions for the prefill forward, and for every image the vision tower input (pixel_values, grid_thw) and output
                  (hooks on model.visual; --blocks also keeps the patch-embed output and every block output for images up to 4096 patches).
  --tf DIR        teacher-forced top-20 (prompt_logprobs) on input + output ids of the decode run saved in DIR (the band of another backend).
  --vqa SETS      short greedy answers (thinking off) of every case of the sets.
One image prompt per forward, no long hooked forwards (the largest case is about 2.5K tokens).
usage: vllm_ref.py --set /src/build/q4m/vis/set --out /src/build/q4m/vis/ref_cutlass --moe-backend cutlass --decode tower,tf --blocks --vqa vqa"""
import argparse
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

IMAGE_PAD = 248056
CAP = dict(on=False, blocks=False, calls=[], pos=None)


def u16(t):
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def install(model):
    vis = model.visual
    info = dict(visual=type(vis).__name__, attn_backend=str(getattr(vis, "attn_backend", "?")), dtype=str(vis.dtype),
                input_norm=type(vis.input_norm).__name__, lm=type(model.language_model).__name__)

    def vis_hook(mod, args, kwargs, out):
        if not CAP["on"]:
            return
        pv = args[0] if args else kwargs.get("x")
        g = kwargs.get("grid_thw", args[1] if len(args) > 1 else None)
        g = g.tolist() if hasattr(g, "tolist") else [list(map(int, x)) for x in g]
        CAP["calls"].append(dict(pv=pv.detach().float().cpu().numpy(), pv_dtype=str(pv.dtype), grid=g, out=u16(out), blocks={}))

    vis.register_forward_hook(vis_hook, with_kwargs=True)

    def blk_hook(i):
        def h(mod, args, out):
            if CAP["on"] and CAP["blocks"] and out.shape[0] <= 4096:
                CAP.setdefault("pending", {})[f"block{i}"] = u16(out.reshape(out.shape[0], -1))
        return h

    for i, b in enumerate(vis.blocks):
        b.register_forward_hook(blk_hook(i))

    def pe_hook(mod, args, out):
        if CAP["on"] and CAP["blocks"] and out.shape[0] <= 4096:
            CAP.setdefault("pending", {})["embed"] = u16(out)

    vis.patch_embed.register_forward_hook(pe_hook)
    core = model.language_model.model

    def core_pre(mod, args, kwargs):
        if CAP["on"] and CAP["pos"] is None:
            p = kwargs.get("positions")
            if p is not None and p.shape[-1] > 1:
                CAP["pos"] = p.detach().cpu().numpy().astype(np.int64)

    core.register_forward_pre_hook(core_pre, with_kwargs=True)
    return info


def load_cases(set_dir, names):
    cases = json.load(open(os.path.join(set_dir, "cases.json")))
    out = []
    for n in names.split(","):
        if n:
            out += [dict(c, set=n) for c in cases[n]]
    return out


def messages_of(case):
    content = [{"type": "image"} if p == "image" else {"type": "text", "text": p} for p in case["parts"]]
    return [{"role": "user", "content": content}]


def prompt_of(tok, case, set_dir):
    ids = tok.apply_chat_template(messages_of(case), tokenize=True, add_generation_prompt=True, enable_thinking=bool(case.get("think", False)))
    ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
    imgs = [Image.open(os.path.join(set_dir, f)).convert("RGB") for f in case["images"]]
    return [int(x) for x in ids], imgs


def collapse(ids):
    out = []
    for t in ids:
        if t == IMAGE_PAD and out and out[-1] == IMAGE_PAD:
            continue
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--moe-backend", default="cutlass")
    ap.add_argument("--decode", default="")
    ap.add_argument("--tf", default="")
    ap.add_argument("--tf-sets", default="tower,tf")
    ap.add_argument("--vqa", default="")
    ap.add_argument("--blocks", action="store_true")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--natural", action="store_true", help="decode stops at EOS (no min_tokens / ignore_eos): every scored step is a step the model really took")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    os.makedirs(a.out, exist_ok=True)
    llm = LLM(model="/model", quantization="modelopt_mixed", trust_remote_code=True, max_model_len=16384, max_num_seqs=1,
              max_num_batched_tokens=16384, enable_prefix_caching=False, kv_cache_dtype="bfloat16", enforce_eager=True,
              gpu_memory_utilization=0.55, kv_cache_memory_bytes=3 * 1024**3, limit_mm_per_prompt={"image": 4, "video": 0},
              moe_backend=a.moe_backend, enable_flashinfer_autotune=False)
    info = llm.apply_model(install)[0]
    print("model info", info, flush=True)
    tok = llm.get_tokenizer()
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None}
    manifest = dict(info=info, moe_backend=a.moe_backend, cases={})

    def gen(ids, imgs, sp):
        return llm.generate([{"prompt_token_ids": ids, "multi_modal_data": {"image": imgs}}], sp, use_tqdm=False)[0]

    if a.decode:
        for case in load_cases(a.set, a.decode):
            ids, imgs = prompt_of(tok, case, a.set)
            d = os.path.join(a.out, case["name"])
            os.makedirs(d, exist_ok=True)
            CAP.update(on=True, blocks=a.blocks, calls=[], pos=None, pending={})
            t0 = time.time()
            r = gen(ids, imgs, SamplingParams(temperature=0.0, max_tokens=a.max_new, logprobs=20, seed=0) if a.natural else
                    SamplingParams(temperature=0.0, max_tokens=a.max_new, min_tokens=a.max_new, ignore_eos=True, logprobs=20, seed=0))
            CAP["on"] = False
            comp = r.outputs[0]
            steps = []
            for tid, lp in zip(comp.token_ids, comp.logprobs):
                ranked = sorted(lp.items(), key=lambda kv: (kv[1].rank if kv[1].rank is not None else 10**9))
                steps.append([[int(k), float(v.logprob)] for k, v in ranked[:20]])
            first_eos = next((j for j, t in enumerate(comp.token_ids) if t in eos), None)
            json.dump(dict(name=case["name"], set=case["set"], parts=case["parts"], images=case["images"], think=bool(case.get("think", False)),
                           template_ids=ids, input_ids=[int(x) for x in r.prompt_token_ids], output_ids=[int(x) for x in comp.token_ids],
                           output_text=comp.text, first_eos_index=first_eos, top20_per_step=steps), open(os.path.join(d, "tokens.json"), "w"))
            if CAP["pos"] is not None:
                np.save(os.path.join(d, "positions.npy"), CAP["pos"])
            grids = []
            for ci, c in enumerate(CAP["calls"]):
                np.save(os.path.join(d, f"vis{ci}_pv.npy"), c["pv"])
                np.save(os.path.join(d, f"vis{ci}_out.npy"), c["out"])
                grids.append(dict(grid=c["grid"], pv_dtype=c["pv_dtype"]))
            for k, v in CAP.get("pending", {}).items():
                np.save(os.path.join(d, f"vis0_{k}.npy"), v)
            json.dump(grids, open(os.path.join(d, "vis.json"), "w"))
            manifest["cases"][case["name"]] = dict(n_in=len(r.prompt_token_ids), n_out=len(comp.token_ids), vis_calls=len(CAP["calls"]),
                                                   grids=[c["grid"] for c in CAP["calls"]], first_eos=first_eos, s=round(time.time() - t0, 2))
            print("decode", case["name"], manifest["cases"][case["name"]], repr(comp.text[:80]), flush=True)
    if a.tf:
        res = {}
        for case in load_cases(a.set, a.tf_sets):
            f = os.path.join(a.tf, case["name"], "tokens.json")
            if not os.path.exists(f):
                continue
            t = json.load(open(f))
            _, imgs = prompt_of(tok, case, a.set)
            n_in = len(t["input_ids"])
            seq = collapse(t["input_ids"]) + t["output_ids"]
            r = gen(seq, imgs, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20))
            assert len(r.prompt_token_ids) == n_in + len(t["output_ids"]), (len(r.prompt_token_ids), n_in, len(t["output_ids"]))
            steps = []
            for j, tk in enumerate(t["output_ids"]):
                dd = r.prompt_logprobs[n_in + j]
                steps.append(dict(tok=tk, lp={int(k): float(v.logprob) for k, v in dd.items()},
                                  top=[int(k) for k, v in sorted(dd.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 10**9)][:20]))
            res[case["name"]] = steps
            print("tf", case["name"], "ok", flush=True)
        json.dump(res, open(os.path.join(a.out, "tf.json"), "w"))
    if a.vqa:
        res = {}
        for case in load_cases(a.set, a.vqa):
            case = dict(case, think=False)
            ids, imgs = prompt_of(tok, case, a.set)
            r = gen(ids, imgs, SamplingParams(temperature=0.0, max_tokens=24, seed=0))
            res[case["name"]] = dict(text=r.outputs[0].text, n_in=len(r.prompt_token_ids), answer=case.get("answer"))
            print("vqa", case["name"], repr(r.outputs[0].text), case.get("answer"), flush=True)
        json.dump(res, open(os.path.join(a.out, "vqa.json"), "w"), indent=1)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
