import json, statistics as st
R = "prof/rep/"
d = json.load(open("prof/json/df_pdl.json"))
print("## anatomy")
print("| ctx | k (T) | GPU cycle ms | verify | drafter ctx step | accept+replay+commit | drafter query pass | gap to next cycle (us) | launches | host call ms | committed / cycle |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
names = {"strata128": "128", "strata8k": "8K", "long32k": "32K"}
for c in ("strata128", "strata8k", "long32k"):
    for K in (3, 7):
        j = json.load(open(f"{R}df_pdl_{c}_K{K}.json")); p = j["phases"]["all"]
        cm = d[f"df_{c}_K{K}_graph_pdl"]["committed_per_cycle"]
        print(f"| {names[c]} | {K} ({K+1}) | **{j['wall_ms']:.2f}** | {p['verify']:.2f} | {p['drafter ctx step']:.2f} | {p['accept+replay+commit']:.2f} | {p['drafter query pass']:.2f} | {j.get('gap_us', 0):.0f} | {j['n']:.0f} | {j['host_ms']:.2f} | {sum(cm)/len(cm):.2f} |")
print("## K3 verify classes by context (PDL critical path ms)")
roles = ["MoE gate/up", "MoE down+combine", "lm_head GEMV (verify)", "GDN in-proj GEMV", "GDN out_proj GEMV", "GDN recurrence", "HC down+inject", "HC up+mix", "DFlash tap HC (5 extra pairs)", "QSA in-proj GEMV", "QSA o_proj GEMV", "QSA prep", "QSA select", "QSA attn split", "QSA attn combine", "router+shared-gate GEMV", "MoE top-k+union"]
print("| role | " + " | ".join(names.values()) + " |"); print("|---|---|---|---|")
for r in roles:
    vals = []
    for c in ("strata128", "strata8k", "long32k"):
        j = json.load(open(f"{R}df_pdl_{c}_K3.json"))["roles"]["all"]
        v = [x for k, x in j.items() if k.endswith("|" + r)]
        vals.append(f"{v[0]['ms']:.2f}" if v else "-")
    print(f"| {r} | " + " | ".join(vals) + " |")
print("## drafter K3 vs K7 (PDL ms)")
for r in ["drafter head GEMV (65536 rows)", "dr down GEMV", "dr gate/up GEMV", "dr qkv GEMV", "dr o_proj GEMV", "dr attn part", "dr bf16 GEMV (conv-kp / selector)", "dr ctx fc GEMV", "dr ctx K/V GEMV", "dr top-16", "dr walk", "dr norm/conv/embed"]:
    out = []
    for K in (3, 7):
        j = json.load(open(f"{R}df_pdl_strata128_K{K}.json"))["roles"]["all"]
        v = [x for k, x in j.items() if k.endswith("|" + r)]
        out.append(f"{v[0]['ms']:.3f} ({v[0]['ms']*1e3/v[0]['n']:.0f} us x {v[0]['n']:.0f})")
    print(f"| {r} | {out[0]} | {out[1]} |")
