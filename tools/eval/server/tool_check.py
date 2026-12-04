#!/usr/bin/env python3
"""G2.3: tool calls through the official openai and anthropic SDKs against a running server.

20 single-tool prompts (weather / calculator; both SDKs; stream and non-stream): each must give a well-formed call with
schema-typed arguments, and a follow-up turn with the tool result must give a final answer. Plus tool_choice
required / named / none, two parallel calls, and parallel tool calls off.

  tools/eval/layer_diff/run.sh pycpu tools/eval/server/tool_check.py --base http://127.0.0.1:8000
"""
import argparse
import json
import sys
import time

import anthropic
import openai

WEATHER = {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {
               "city": {"type": "string", "description": "City name"},
               "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}
CALC = {"name": "calculator", "description": "Evaluate an arithmetic expression exactly.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "The expression, e.g. 2*(3+4)"},
            "precision": {"type": "integer", "description": "Decimal places in the result"}}, "required": ["expression"]}}
OAI_TOOLS = [{"type": "function", "function": f} for f in (WEATHER, CALC)]
ANT_TOOLS = [{"name": f["name"], "description": f["description"], "input_schema": f["parameters"]} for f in (WEATHER, CALC)]

PROMPTS = [
    ("get_weather", "What's the weather like in Paris right now?"),
    ("calculator", "Use the calculator: what is 1234 * 5678?"),
    ("get_weather", "Is it raining in Tokyo? Check please, in celsius."),
    ("calculator", "Compute (17.5 + 3) / 4 with 3 decimal places."),
    ("get_weather", "How warm is it in Buenos Aires today, in fahrenheit?"),
    ("calculator", "What is 2 to the power of 20? Use the tool."),
    ("get_weather", "Weather check for Reykjavík, please."),
    ("calculator", "Please calculate 98765 - 12345 * 3."),
    ("get_weather", "I'm flying to Nairobi tomorrow. What's the weather there now?"),
    ("calculator", "Evaluate sqrt(2) * 100 rounded to 2 decimals using the calculator."),
]


def fake_result(name, args):
    if name == "get_weather":
        return json.dumps({"city": args.get("city"), "temperature": 21, "unit": args.get("unit", "celsius"),
                           "conditions": "partly cloudy"})
    # a correct result: a wrong one makes the model (rightly) call the calculator again to double-check
    import math
    expr = str(args.get("expression", "")).replace("^", "**")
    try:
        v = eval(expr, {"__builtins__": {}}, {"sqrt": math.sqrt, "pi": math.pi, "pow": pow, "round": round})  # noqa: S307
        v = round(v, args.get("precision", 6)) if isinstance(args.get("precision", 6), int) else v
        return json.dumps({"result": v})
    except Exception as ex:  # noqa: BLE001
        return json.dumps({"error": str(ex)})


def typed_ok(name, args):
    if not isinstance(args, dict):
        return False
    if name == "get_weather":
        return isinstance(args.get("city"), str) and args["city"] and args.get("unit", "celsius") in ("celsius", "fahrenheit")
    if name == "calculator":
        return isinstance(args.get("expression"), str) and args["expression"] and (
            "precision" not in args or isinstance(args["precision"], int) and not isinstance(args["precision"], bool))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default="none")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--only", default="", help="gate | extra (default both)")
    a = ap.parse_args()
    oc = openai.OpenAI(base_url=a.base + "/v1", api_key=a.key, timeout=600)
    ac = anthropic.Anthropic(base_url=a.base, api_key=a.key, timeout=600)
    fails = []

    def check(name, ok, info="", gate=False):
        print(f"{'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok and not gate:  # the 20 G2.3 prompts are gated on the count (>= 19)
            fails.append(name)
        return ok

    # ---- OpenAI ----
    def oai_turn(msgs, stream, **kw):
        if not stream:
            r = oc.chat.completions.create(model="any", messages=msgs, tools=OAI_TOOLS, max_tokens=a.max_tokens, **kw)
            m = r.choices[0].message
            calls = [(c.id, c.function.name, c.function.arguments) for c in (m.tool_calls or [])]
            return m.content, calls, r.choices[0].finish_reason
        content, calls, fin = [], {}, None
        for ch in oc.chat.completions.create(model="any", messages=msgs, tools=OAI_TOOLS, max_tokens=a.max_tokens,
                                             stream=True, **kw):
            if not ch.choices:
                continue
            d = ch.choices[0].delta
            content.append(d.content or "")
            for tc in d.tool_calls or []:
                c = calls.setdefault(tc.index, ["", "", ""])
                c[0] += tc.id or ""
                c[1] += (tc.function.name or "") if tc.function else ""
                c[2] += (tc.function.arguments or "") if tc.function else ""
            fin = ch.choices[0].finish_reason or fin
        return "".join(content), [tuple(calls[k]) for k in sorted(calls)], fin

    def oai_case(i, want, prompt, stream):
        msgs = [{"role": "user", "content": prompt}]
        t0 = time.time()
        content, calls, fin = oai_turn(msgs, stream)
        args = [json.loads(c[2]) for c in calls]
        ok = (fin == "tool_calls" and len(calls) >= 1 and calls[0][1] == want and calls[0][0].startswith("call_")
              and all(typed_ok(c[1], x) for c, x in zip(calls, args)))
        info = f"calls={[(c[1], x) for c, x in zip(calls, args)]} finish={fin}"
        if ok:
            msgs.append({"role": "assistant", "content": content or None, "tool_calls": [
                {"id": c[0], "type": "function", "function": {"name": c[1], "arguments": c[2]}} for c in calls]})
            for c, x in zip(calls, args):
                msgs.append({"role": "tool", "tool_call_id": c[0], "content": fake_result(c[1], x)})
            content2, calls2, fin2 = oai_turn(msgs, stream)
            ok = fin2 == "stop" and bool((content2 or "").strip()) and not calls2
            info += f" -> final finish={fin2} {(content2 or '')[:80]!r}"
        return check(f"G2.3 openai {'stream' if stream else 'non-stream'} #{i} {want}", ok, f"{info} ({time.time() - t0:.1f}s)",
                     gate=True)

    # ---- Anthropic ----
    def ant_turn(msgs, stream, **kw):
        if not stream:
            r = ac.messages.create(model="any", messages=msgs, tools=ANT_TOOLS, max_tokens=a.max_tokens, **kw)
            return r.content, r.stop_reason, None
        with ac.messages.stream(model="any", messages=msgs, tools=ANT_TOOLS, max_tokens=a.max_tokens, **kw) as s:
            nd = 0
            for ev in s:
                if ev.type == "content_block_delta" and ev.delta.type == "input_json_delta":
                    nd += 1
            r = s.get_final_message()
        return r.content, r.stop_reason, nd

    def ant_case(i, want, prompt, stream, thinking):
        kw = {"thinking": {"type": "enabled", "budget_tokens": 2048}} if thinking else {}
        msgs = [{"role": "user", "content": prompt}]
        t0 = time.time()
        blocks, sr, nd = ant_turn(msgs, stream, **kw)
        tus = [b for b in blocks if b.type == "tool_use"]
        ok = (sr == "tool_use" and len(tus) >= 1 and tus[0].name == want and tus[0].id.startswith("toolu_")
              and all(typed_ok(b.name, b.input) for b in tus) and (nd is None or nd == len(tus)))
        info = f"tool_use={[(b.name, b.input) for b in tus]} stop={sr}"
        if ok:
            msgs.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in blocks]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b.id,
                                                      "content": fake_result(b.name, b.input)} for b in tus]})
            blocks2, sr2, _ = ant_turn(msgs, stream, **kw)
            text = "".join(b.text for b in blocks2 if b.type == "text")
            ok = sr2 == "end_turn" and bool(text.strip()) and not any(b.type == "tool_use" for b in blocks2)
            info += f" -> final stop={sr2} {text[:80]!r}"
        return check(f"G2.3 anthropic {'stream' if stream else 'non-stream'}{' thinking' if thinking else ''} #{i} {want}",
                     ok, f"{info} ({time.time() - t0:.1f}s)", gate=True)

    n_ok = 0
    if a.only in ("", "gate"):
        for i, (want, prompt) in enumerate(PROMPTS):
            n_ok += oai_case(i, want, prompt, stream=i % 2 == 1)
        for i, (want, prompt) in enumerate(PROMPTS):
            n_ok += ant_case(i, want, prompt, stream=i % 2 == 0, thinking=i % 4 < 2)
        check(f"G2.3: {n_ok}/20 well-formed calls with a final answer (gate >= 19)", n_ok >= 19)

    if a.only in ("", "extra"):
        q = [{"role": "user", "content": "Tell me a fun fact about octopuses."}]
        _, calls, fin = oai_turn(q, False, tool_choice="required")
        check("openai tool_choice=required", fin == "tool_calls" and len(calls) >= 1, f"{calls} {fin}")
        _, calls, fin = oai_turn(q, True, tool_choice={"type": "function", "function": {"name": "calculator"}})
        check("openai named tool_choice (stream)", fin == "tool_calls" and calls and calls[0][1] == "calculator"
              and typed_ok("calculator", json.loads(calls[0][2])), f"{calls} {fin}")
        content, calls, fin = oai_turn([{"role": "user", "content": "What's the weather in Paris?"}], False,
                                       tool_choice="none")
        check("openai tool_choice=none", fin == "stop" and not calls and bool(content), f"{(content or '')[:80]!r} {fin}")
        two = [{"role": "user", "content": "Get the current weather in both Paris and Rome (two separate calls)."}]
        _, calls, fin = oai_turn(two, True)
        check("openai two parallel calls (stream)", fin == "tool_calls" and len(calls) == 2
              and {json.loads(c[2])["city"] for c in calls} >= {"Paris", "Rome"}, f"{calls}")
        _, calls, fin = oai_turn(two, False, parallel_tool_calls=False)
        check("openai parallel_tool_calls=false", fin == "tool_calls" and len(calls) == 1, f"{calls}")
        blocks, sr, _ = ant_turn(q, False, tool_choice={"type": "any"})
        check("anthropic tool_choice any", sr == "tool_use" and any(b.type == "tool_use" for b in blocks), f"{blocks} {sr}")
        blocks, sr, _ = ant_turn(q, True, tool_choice={"type": "tool", "name": "get_weather"},
                              thinking={"type": "enabled", "budget_tokens": 1024})
        tus = [b for b in blocks if b.type == "tool_use"]
        check("anthropic named tool + thinking (stream)", sr == "tool_use" and tus and tus[0].name == "get_weather"
              and typed_ok("get_weather", tus[0].input), f"{[(b.name, b.input) for b in tus]} {sr}")
        blocks, sr, _ = ant_turn([{"role": "user", "content": "Weather in Paris and Rome?"}], False,
                              tool_choice={"type": "auto", "disable_parallel_tool_use": True})
        tus = [b for b in blocks if b.type == "tool_use"]
        check("anthropic disable_parallel_tool_use", sr == "tool_use" and len(tus) == 1, f"{[(b.name, b.input) for b in tus]}")

    print(f"tool_check: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
