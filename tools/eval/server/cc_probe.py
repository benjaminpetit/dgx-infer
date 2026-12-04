#!/usr/bin/env python3
"""G1.5 Claude Code size probe: rendered prompt tokens of captured /v1/messages request bodies (system, messages, tools).

  tools/eval/layer_diff/run.sh pycpu tools/eval/server/cc_probe.py --model /model build/cc_req*.json
Capture the bodies by pointing ANTHROPIC_BASE_URL at any endpoint that saves POST bodies (the request is the same either way).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
from server.config import ServerConfig, load_model_defaults  # noqa: E402
from server.anthropic_api import _prompt  # noqa: E402
from server.convert import anthropic_tool_spec  # noqa: E402
from server.template import ChatTemplate  # noqa: E402
from server.tokenizer import Tok  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    tok = Tok(a.model)
    tmpl = ChatTemplate(a.model, tok)
    cfg = load_model_defaults(ServerConfig(model=a.model))
    for f in a.files:
        b = json.load(open(f))
        _, with_tools, _ = _prompt(cfg, tmpl, b, anthropic_tool_spec(b))
        _, no_tools, _ = _prompt(cfg, tmpl, b)
        sys_txt = b.get("system")
        sys_txt = sys_txt if isinstance(sys_txt, str) else "\n\n".join(x.get("text", "") for x in sys_txt or [])
        tool_tok = {t.get("name"): len(tok.encode(json.dumps(t, ensure_ascii=False))) for t in b.get("tools", [])}
        print(f"{os.path.basename(f)}: model={b.get('model')} tools={len(b.get('tools', []))} max_tokens={b.get('max_tokens')} "
              f"P(with tools)={len(with_tools)} P(no tools)={len(no_tools)} system={len(tok.encode(sys_txt))} tokens; "
              f"room under 16384 = {16384 - len(with_tools)}")
        print("   largest tools (raw JSON tokens):", sorted(tool_tok.items(), key=lambda x: -x[1])[:6])


if __name__ == "__main__":
    main()
