#!/usr/bin/env python3
"""LX (1M context): needle prompts for qwen4_moe at 128K / 256K / 512K / 1M. Token ids only (CPU, tokenizer). Same recipe as
tools/eval/long/needles.py: depth DD in {05, 25, 50, 75, 95} % of the document body, two needles per prompt (`# config value <WORD> = <7-digit
number>`, B at the first line boundary at least 256 tokens after A), question after the documents, thinking off, so 5 prompts x 2 needles = 10
needles per length. Haystack: Python source of the image (stdlib without tests, then site-packages), one stream, a prefix of it per length.
Insertion is in token space so the total length is exact. Seed 20261204. Existing files are never overwritten.
  docker run --rm --entrypoint python3 -e HOME=/tmp -v $HOME/models/qwen4-35b-a3b-nvfp4-lil:/model:ro -v $PWD:/src \
     vllm/vllm-openai:qwen4-arm64-cu132 /src/tools/ref_dump_q4m/make_needles_lx.py --out /src/goldens/q4m/needles"""
import argparse
import json
import os
import random
import sysconfig

from transformers import AutoTokenizer

LENGTHS = {"32k": 32704, "64k": 65472, "128k": 131008, "256k": 262080, "512k": 524224, "1m": 1048000}  # TC1: + 32k / 64k (phase 8.5 lengths)
DEPTHS = [5, 25, 50, 75, 95]
WORDS = ["AMBER", "BASALT", "CEDAR", "DELTA", "EMBER", "FJORD", "GARNET", "HARBOR", "INDIGO", "JUNIPER", "KESTREL",
         "LAGOON", "MAGNET", "NECTAR", "OBSIDIAN", "PEBBLE", "QUARTZ", "RAVEN", "SAFFRON", "TUNDRA", "UMBER", "VELVET",
         "WILLOW", "XENON", "YARROW", "ZEPHYR", "ANVIL", "BRAMBLE", "CINDER", "DUNE", "EASEL", "FERN", "GLACIER",
         "HAZEL", "IVORY", "JASPER", "KELP", "LANTERN", "MAPLE", "NOMAD", "OCHRE", "PRISM", "QUILL", "RIDGE", "SPRUCE",
         "THISTLE", "UPLAND", "VISTA", "WHARF", "YEW"]
GAP = 256


def question(w1, w2):
    return ("\n\nThe files above are Python standard library source code. Two lines in them have the form "
            "`# config value <NAME> = <number>`. What are the values of config value " + w1 + " and config value " + w2 +
            "? Answer with exactly two lines, `" + w1 + " = <number>` and `" + w2 + " = <number>`, and nothing else.")


def haystack_files():
    std = sysconfig.get_paths()["stdlib"]
    roots = [std, sysconfig.get_paths()["purelib"]]
    files = []
    for root in roots:
        for dp, dn, fn in os.walk(root):
            dn[:] = sorted(d for d in dn if d not in ("test", "tests", "__pycache__", "idlelib", "lib2to3", "site-packages", "ensurepip", "turtledemo"))
            for f in sorted(fn):
                if f.endswith(".py"):
                    files.append(os.path.join(dp, f))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default=",".join(LENGTHS))
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    lengths = a.lengths.split(",")
    need = max(LENGTHS[x] for x in lengths)
    body_all, used = [], []
    for f in haystack_files():
        try:
            txt = open(f, encoding="utf-8").read()
        except Exception:
            continue
        if len(txt) < 200:
            continue
        body_all += tok.encode(f"### File: {os.path.relpath(f, '/')}\n" + txt + "\n\n", add_special_tokens=False)
        used.append(f)
        if len(body_all) >= need + 4096:
            break
    assert len(body_all) >= need, (len(body_all), need)
    print("haystack", len(body_all), "tokens from", len(used), "files", flush=True)
    marker = "\u0001BODY\u0001"
    rng = random.Random(20261204)
    words = list(WORDS)
    rng.shuffle(words)
    wi = 0
    for L in lengths:
        total = LENGTHS[L]
        for d in DEPTHS:
            name = f"n{L}_d{d:02d}"
            w1, w2 = words[wi % len(words)], words[(wi + 1) % len(words)]
            wi += 2
            v1, v2 = rng.randrange(1000000, 10000000), rng.randrange(1000000, 10000000)
            path = os.path.join(a.out, name, "tokens.json")
            if os.path.exists(path):
                print(name, "exists; kept", flush=True)
                continue
            lines = [f"# config value {w1} = {v1}\n", f"# config value {w2} = {v2}\n"]
            nid = [tok.encode(x, add_special_tokens=False) for x in lines]
            q = question(w1, w2)
            chat = tok.apply_chat_template([{"role": "user", "content": marker + q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            pre_t, post_t = chat.split(marker)
            pre, post = tok.encode(pre_t, add_special_tokens=False), tok.encode(post_t, add_special_tokens=False)
            n = total - len(pre) - len(post) - len(nid[0]) - len(nid[1])
            body = body_all[:n]
            ends_nl = [tok.decode([t]).endswith("\n") for t in body]

            def boundary_at(i):
                while i < len(body) and not ends_nl[i - 1]:
                    i += 1
                assert i < len(body), (name, "no line boundary")
                return i

            p1 = boundary_at(max(1, round(d / 100 * len(body))))
            p2 = boundary_at(p1 + GAP)
            ids = pre + body[:p1] + nid[0] + body[p1:p2] + nid[1] + body[p2:] + post
            assert len(ids) == total, (name, len(ids), total)
            off = len(pre)
            needles = [dict(word=w1, value=v1, line=lines[0].rstrip("\n"), depth=d, tok_pos=off + p1),
                       dict(word=w2, value=v2, line=lines[1].rstrip("\n"), depth=d, tok_pos=off + p2 + len(nid[0]))]
            for nd, t in zip(needles, nid):
                assert ids[nd["tok_pos"]:nd["tok_pos"] + len(t)] == t
            os.makedirs(os.path.dirname(path), exist_ok=True)
            json.dump(dict(name=name, input_ids=ids, needles=needles, question=q, answer=f"{w1} = {v1}\n{w2} = {v2}"), open(path, "w"))
            print(name, len(ids), "tokens; needles at", [x["tok_pos"] for x in needles], flush=True)


if __name__ == "__main__":
    main()
