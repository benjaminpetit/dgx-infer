# extract per-round features + realised acceptance from the S1 vLLM dumps (greedy) -> npz per config
import sys, glob, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ptload
root = "/private/tmp/claude-501/s/635195049867/scratchpad/s1/dumps"
for cfg in ["tap_block_input_k3", "tap_block_input_k7"]:
    rows = []
    for cd in sorted(glob.glob(f"{root}/{cfg}/*")):
        case = os.path.basename(cd)
        if not os.path.isdir(cd) or case in ("warmup", "done", "nocase"): continue
        streams = {}
        for f in sorted(glob.glob(f"{cd}/r*.pt")):
            rec = ptload.load(f)
            for i, q in enumerate(rec["reqs"]):
                q = {k: v for k, v in q.items() if k not in ("taps", "hidden", "verified_ids", "ctx_pos")}
                streams.setdefault(q.get("req_id") or f"req{i}", []).append(q)
        for rid, st in streams.items():
            for i in range(1, len(st)):
                q, prev = st[i], st[i - 1]
                if q.get("is_prefill") or int(q["num_sampled"]) <= 0: continue
                ndr = int(q["num_scheduled"]) - 1
                if ndr < 1 or prev.get("draft_tokens") is None or prev.get("realised") is None: continue
                acc = max(0, min(int(q["num_sampled"]) - 1, ndr))
                rows.append(dict(case=case, ndr=ndr, acc=acc, realised=np.asarray(prev["realised"], np.float32),
                                 unary=np.asarray(prev["unary"], np.float32), draft=np.asarray(prev["draft_tokens"]),
                                 cand=np.asarray(prev["cand_ids"]), pos=int(prev["query_pos"][0])))
    k = rows[0]["realised"].shape[0]
    np.savez(f"{cfg}.npz", case=np.array([r["case"] for r in rows]), ndr=np.array([r["ndr"] for r in rows]),
             acc=np.array([r["acc"] for r in rows]), realised=np.stack([r["realised"] for r in rows]),
             unary=np.stack([r["unary"] for r in rows]), draft=np.stack([r["draft"] for r in rows]),
             cand=np.stack([r["cand"] for r in rows]), pos=np.array([r["pos"] for r in rows]))
    print(cfg, len(rows), "rounds, k", k, "ndr hist", np.bincount([r["ndr"] for r in rows]))
