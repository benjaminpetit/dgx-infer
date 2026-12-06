#!/usr/bin/env python3
"""Phase V: the image API of the running q4m server, end to end over HTTP (stdlib only).
  * VQA sanity set (cases.json "vqa"): OpenAI chat `image_url` data: URLs, thinking off, temperature 0, 24 tokens; scored by answer containment, next to
    vLLM's answers on the same images (--vllm vqa.json of tools/q4m_vision/vllm_ref.py)
  * API shapes: Anthropic `image` (base64), /v1/responses `input_image`, two images in one message, a follow-up turn (prefix cache), count_tokens
  * 400s: http(s) URL with the fetch off, logprobs with an image, a corrupt image, a video part
  * speed: streamed long answer on an image prompt (TTFT, tok/s) and on a text prompt
usage: http_vqa.py --base http://127.0.0.1:8010 --set build/q4m/vis/set --vllm build/q4m/vis/ref_cutlass/vqa.json --out build/q4m/vis/http_vqa.json"""
import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request

RES = {"gates": {}, "info": {}}
FAILS = []


def check(tag, ok, info=""):
    print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
    RES["gates"][tag] = {"ok": bool(ok), "info": info}
    if not ok:
        FAILS.append(tag)


def post(base, path, body, headers=None, stream=False):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"content-type": "application/json", "x-dgxi-debug": "1", **(headers or {})})
    try:
        r = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    if not stream:
        return r.status, json.loads(r.read())
    t0, first, n, text = time.time(), None, 0, ""
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        for ch in d.get("choices", []):
            c = ch.get("delta", {}).get("content")
            if c:
                first = first or time.time()
                text += c
        if d.get("usage"):
            n = d["usage"].get("completion_tokens", n)
    t1 = time.time()
    return 200, dict(text=text, ttft=(first or t1) - t0, wall=t1 - t0, completion_tokens=n, tok_s=(n - 1) / max(t1 - (first or t1), 1e-9))


def data_url(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


def chat(base, model, content, n=24, **kw):
    body = dict(model=model, messages=[{"role": "user", "content": content}], max_tokens=n, temperature=0, chat_template_kwargs={"enable_thinking": False}, **kw)
    return post(base, "/v1/chat/completions", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--vllm", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    a = ap.parse_args()
    cases = json.load(open(os.path.join(a.set, "cases.json")))
    vl = json.load(open(a.vllm)) if a.vllm else {}

    def parts(c):
        it = iter(c["images"])
        return [{"type": "image_url", "image_url": {"url": data_url(os.path.join(a.set, next(it)))}} if p == "image" else {"type": "text", "text": p} for p in c["parts"]]

    def right(text, ans):
        t = text.lower()
        return any(x.lower() in t for x in ans)

    rows, ours_ok, vllm_ok, same = [], 0, 0, 0
    for c in cases["vqa"]:
        st, r = chat(a.base, a.model, parts(c))
        text = r["choices"][0]["message"]["content"] if st == 200 else f"HTTP {st}: {r}"
        vt = vl.get(c["name"], {}).get("text", "")
        o, v = right(text, c["answer"]), right(vt, c["answer"])
        ours_ok, vllm_ok, same = ours_ok + o, vllm_ok + v, same + (text.strip().lower() == vt.strip().lower())
        rows.append(dict(name=c["name"], answer=c["answer"], ours=text, vllm=vt, ours_ok=o, vllm_ok=v, prompt_tokens=(r.get("usage") or {}).get("prompt_tokens")))
        print("vqa", c["name"], repr(text), "| vllm", repr(vt), "|", c["answer"], "ours", "ok" if o else "WRONG", "vllm", "ok" if v else "WRONG", flush=True)
    RES["vqa"] = dict(rows=rows, n=len(rows), ours_correct=ours_ok, vllm_correct=vllm_ok, same_text=same)
    check("V-vqa: ours >= vLLM - 2 correct answers on the 40-question set", ours_ok >= vllm_ok - 2, f"ours {ours_ok}/{len(rows)}, vLLM {vllm_ok}/{len(rows)}, identical answer text {same}/{len(rows)}")

    c0 = cases["tf"][0]
    img0 = os.path.join(a.set, c0["images"][0])
    b64 = base64.b64encode(open(img0, "rb").read()).decode()
    # ---- API shapes
    st, r = post(a.base, "/v1/messages", dict(model=a.model, max_tokens=40, temperature=0, thinking={"type": "disabled"}, messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}, {"type": "text", "text": "Which shapes do you see? One short sentence."}]}]))
    txt = " ".join(b.get("text", "") for b in r.get("content", [])) if st == 200 else str(r)
    check("V-api: Anthropic image block (base64)", st == 200 and any(s in txt.lower() for s in ("circle", "square", "triangle")) and r["usage"]["input_tokens"] + r["usage"].get("cache_read_input_tokens", 0) > 190,
          f"{st} usage {r.get('usage')} {txt[:100]!r}")
    st, r = post(a.base, "/v1/messages/count_tokens", dict(model=a.model, messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}, {"type": "text", "text": "Which shapes do you see? One short sentence."}]}]))
    check("V-api: Anthropic count_tokens counts the image tokens", st == 200 and r.get("input_tokens", 0) > 190, f"{st} {r}")
    st, r = post(a.base, "/v1/responses", dict(model=a.model, max_output_tokens=40, temperature=0, reasoning={"effort": "none"}, input=[{"role": "user", "content": [
        {"type": "input_image", "image_url": data_url(img0)}, {"type": "input_text", "text": "Which shapes do you see? One short sentence."}]}]))
    check("V-api: /v1/responses input_image", st == 200 and any(s in json.dumps(r).lower() for s in ("circle", "square", "triangle")), f"{st} {json.dumps(r)[:200]}")
    c3 = cases["tf"][3]
    st, r = chat(a.base, a.model, parts(c3), n=60)
    check("V-api: two images in one message", st == 200 and len(r["choices"][0]["message"]["content"]) > 10, f"{st} {r.get('usage')} {str(r['choices'][0]['message']['content'])[:80]!r}" if st == 200 else f"{st} {r}")
    # follow-up turn on a large image: the second request restores the first one's snapshot
    c4 = cases["tf"][4]
    m1 = [{"role": "user", "content": parts(c4)}]
    st1, r1 = post(a.base, "/v1/chat/completions", dict(model=a.model, messages=m1, max_tokens=40, temperature=0, chat_template_kwargs={"enable_thinking": False}))
    m2 = m1 + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}, {"role": "user", "content": "Which colours appear?"}] if st1 == 200 else m1
    st2, r2 = post(a.base, "/v1/chat/completions", dict(model=a.model, messages=m2, max_tokens=40, temperature=0, chat_template_kwargs={"enable_thinking": False}))
    cached = ((r2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) if st2 == 200 else 0
    check("V-api: follow-up turn of an image conversation hits the prefix cache", st1 == 200 and st2 == 200 and cached >= 1024, f"{st1} {st2} usage {r2.get('usage')}")
    # ---- 400s
    st, r = chat(a.base, a.model, [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}, {"type": "text", "text": "hi"}])
    check("V-400: http(s) image URL with the fetch off", st == 400, f"{st} {json.dumps(r)[:200]}")
    st, r = chat(a.base, a.model, parts(c0), logprobs=True, top_logprobs=3)
    check("V-400: logprobs with an image", st == 400, f"{st} {json.dumps(r)[:160]}")
    st, r = chat(a.base, a.model, [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"not a png at all").decode()}}, {"type": "text", "text": "hi"}])
    check("V-400: corrupt image", st == 400, f"{st} {json.dumps(r)[:160]}")
    st, r = chat(a.base, a.model, [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}, {"type": "text", "text": "hi"}])
    check("V-400: video part", st == 400, f"{st} {json.dumps(r)[:160]}")
    st, r = chat(a.base, a.model, [{"type": "text", "text": "Say hello."}])
    check("V-api: text request still works", st == 200, f"{st} {str(r)[:120]}")
    # ---- speed (streamed)
    sp = {}
    for name, content in (("image_448", [{"type": "image_url", "image_url": {"url": data_url(img0)}}, {"type": "text", "text": "Write a 200-word story inspired by this picture."}]),
                          ("image_1024x768", [{"type": "image_url", "image_url": {"url": data_url(os.path.join(a.set, cases["tf"][1]["images"][0]))}}, {"type": "text", "text": "Write a 200-word story inspired by this picture."}]),
                          ("text", [{"type": "text", "text": "Write a 200-word story about three coloured shapes."}])):
        best = None
        for _ in range(2):
            st, r = post(a.base, "/v1/chat/completions", dict(model=a.model, messages=[{"role": "user", "content": content + [{"type": "text", "text": f" (variant {time.time()})"}]}], max_tokens=256,
                                                             temperature=0, stream=True, stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False}), stream=True)
            if st == 200 and (best is None or r["tok_s"] > best["tok_s"]):
                best = dict(ttft_s=r["ttft"], tok_s=r["tok_s"], n=r["completion_tokens"])
        sp[name] = best
        print("speed", name, best, flush=True)
    RES["speed"] = sp
    RES["fails"] = FAILS
    json.dump(RES, open(a.out, "w"), indent=1)
    print("FAILS", FAILS, flush=True)


if __name__ == "__main__":
    main()
