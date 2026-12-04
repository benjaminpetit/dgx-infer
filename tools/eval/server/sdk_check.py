#!/usr/bin/env python3
"""G1.3: the official openai and anthropic SDKs against a running server (stream + non-stream, reasoning, thinking blocks).

  tools/eval/layer_diff/run.sh pycpu tools/eval/server/sdk_check.py --base http://127.0.0.1:8000
"""
import argparse
import sys

import anthropic
import openai


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default="none")
    a = ap.parse_args()
    fails = []

    def check(name, ok, info=""):
        print(f"{'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            fails.append(name)

    oc = openai.OpenAI(base_url=a.base + "/v1", api_key=a.key)
    q = [{"role": "user", "content": "What is 17 * 23? Answer with the number."}]
    r = oc.chat.completions.create(model="any", messages=q, max_tokens=1024, temperature=0)
    m = r.choices[0].message
    rc = getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning_content")
    check("openai non-stream", "391" in (m.content or "") and bool(rc), f"content={m.content!r} reasoning={len(rc or '')} chars "
          f"finish={r.choices[0].finish_reason} usage={r.usage.prompt_tokens}/{r.usage.completion_tokens}")
    parts, rparts, fin, usage = [], [], None, None
    for ch in oc.chat.completions.create(model="any", messages=q, max_tokens=1024, temperature=0, stream=True,
                                         stream_options={"include_usage": True}):
        if ch.usage:
            usage = ch.usage
        if ch.choices:
            d = ch.choices[0].delta
            parts.append(d.content or "")
            rparts.append((d.model_extra or {}).get("reasoning_content") or "")
            fin = ch.choices[0].finish_reason or fin
    check("openai stream", "".join(parts) == m.content and "".join(rparts) == rc and fin == "stop" and usage is not None,
          f"content={''.join(parts)!r} finish={fin} usage={usage and usage.completion_tokens}")

    ac = anthropic.Anthropic(base_url=a.base, api_key=a.key)
    msg = ac.messages.create(model="dgxi-test", max_tokens=1024, messages=q)
    kinds = [b.type for b in msg.content]
    check("anthropic non-stream", kinds == ["thinking", "text"] and "391" in msg.content[-1].text and msg.stop_reason == "end_turn",
          f"blocks={kinds} text={msg.content[-1].text!r} usage={msg.usage.input_tokens}/{msg.usage.output_tokens}")
    with ac.messages.stream(model="dgxi-test", max_tokens=1024, messages=q,
                            thinking={"type": "enabled", "budget_tokens": 1024}) as s:
        th, tx = [], []
        for ev in s:
            if ev.type == "content_block_delta":
                if ev.delta.type == "thinking_delta":
                    th.append(ev.delta.thinking)
                elif ev.delta.type == "text_delta":
                    tx.append(ev.delta.text)
        fm = s.get_final_message()
    check("anthropic stream (thinking)", [b.type for b in fm.content] == ["thinking", "text"] and "".join(tx) == fm.content[-1].text
          and len(th) > 0 and fm.stop_reason == "end_turn", f"text={''.join(tx)!r} thinking={len(''.join(th))} chars")
    msg = ac.messages.create(model="x", max_tokens=200, messages=[{"role": "user", "content": "Say hello."}],
                             thinking={"type": "disabled"})
    check("anthropic thinking disabled", [b.type for b in msg.content] == ["text"], repr(msg.content[0].text))
    n = ac.messages.count_tokens(model="x", messages=q)
    check("anthropic count_tokens", n.input_tokens > 0, str(n.input_tokens))
    print("sdk_check:", "PASS" if not fails else f"FAIL {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
