"""Runs tools/eval/server/q4m_parser_cases.py through vLLM's qwen4 parser (reasoning + tool calls) and writes the result JSON.
CPU only; needs the vLLM qwen4 image (vllm/vllm-openai:qwen4-arm64-cu132) and the model directory (the real Qwen4Tokenizer, with
trust_remote_code, encodes each case's text so `<think>` / `<tool_call>` are control token ids as in a real stream):

  docker run --rm --entrypoint python3 -u $(id -u):$(id -g) -e HOME=/tmp -v $HOME/models/qwen4-35b-a3b-nvfp4-lil:/model:ro \
      -v $PWD:/src -w /src vllm/vllm-openai:qwen4-arm64-cu132 tools/eval/server/q4m_vllm_parser_ref.py \
      tests/server/data/q4m_parser_vllm.json

Output: {"vllm_image": ..., "cases": {id: {"reasoning", "content", "tool_calls": [{"name", "arguments"(JSON object)}]}}}.
The server's tests read it (tests/server/test_q4m_parsers.py); regenerate only when the case list changes."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4m_parser_cases import CASES  # noqa: E402


def main(out_path):
    from transformers import AutoTokenizer
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.qwen4 import Qwen4Parser

    tok = AutoTokenizer.from_pretrained("/model", trust_remote_code=True)
    res = {}
    for c in CASES:
        req = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "x"}], tools=c["tools"],
                                    tool_choice="auto" if c["tools"] else None)
        p = Qwen4Parser(tok, req.tools, chat_template_kwargs={"enable_thinking": c["thinking"]})
        ids = tok.encode(c["text"])
        try:
            reasoning, content, calls = p.parse(c["text"], req, enable_auto_tools=bool(c["tools"]), model_output_token_ids=ids)
            res[c["id"]] = {"reasoning": reasoning, "content": content,
                            "tool_calls": [{"name": t.name, "arguments": json.loads(t.arguments)} for t in (calls or [])]}
        except Exception as ex:  # noqa: BLE001
            res[c["id"]] = {"error": f"{type(ex).__name__}: {ex}"}
    with open(out_path, "w") as f:
        json.dump({"vllm_image": "vllm/vllm-openai:qwen4-arm64-cu132", "cases": res}, f, indent=1, ensure_ascii=False, sort_keys=True)
    print(f"wrote {out_path}: {len(res)} cases")


if __name__ == "__main__":
    main(sys.argv[1])
