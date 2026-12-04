"""Output-parsing cases of qwen4_moe (docs/qwen4_plan.md 5.3, phase Q6). Pure data, no imports of vLLM or the server.

Each case: id, thinking (the prompt ends in an open <think>), text (the model's output after the prompt, control tokens spelled
as text; `<think>` / `</think>` / `<tool_call>` / `</tool_call>` are single control tokens in the real stream), tools (OpenAI tool
list or None).
tools/eval/server/q4m_vllm_parser_ref.py runs these through vLLM's `qwen4` parser (the qwen4 image, CPU only) and writes
tests/server/data/q4m_parser_vllm.json; tests/server/test_q4m_parsers.py compares the server's OutputPipeline with it."""


def call(name, *params, close_fn=True, close_call=True):
    s = f"<tool_call>\n<function={name}>\n"
    for k, v in params:
        s += f"<parameter={k}>\n{v}\n</parameter>\n"
    if close_fn:
        s += "</function>\n"
    if close_call:
        s += "</tool_call>"
    return s


def fn(name, **props):
    return {"type": "function", "function": {"name": name, "description": "d",
                                              "parameters": {"type": "object", "properties": props}}}


TOOLS = [
    fn("lookup", city={"type": "string"}, n={"type": "integer"}, flag={"type": "boolean"}, xs={"type": "array"},
       obj={"type": "object"}, x={"type": "number"}, code={"type": "string"}),
    fn("noargs"),
]

CASES = [
    {"id": "plain_off", "thinking": False, "text": "Hello there.", "tools": None},
    {"id": "plain_off_tools", "thinking": False, "text": "Hello there.", "tools": TOOLS},
    {"id": "think_basic", "thinking": True, "text": "I should greet.</think>Hello there.", "tools": None},
    {"id": "think_newlines", "thinking": True, "text": "\nI should greet.\n</think>\n\nHello there.", "tools": None},
    {"id": "think_empty", "thinking": True, "text": "</think>Hello there.", "tools": None},
    {"id": "think_unterminated", "thinking": True, "text": "still thinking about it", "tools": None},
    {"id": "think_dup_open", "thinking": True, "text": "<think>reason</think>answer", "tools": None},
    {"id": "think_dup_close", "thinking": True, "text": "reason</think>answer</think>more", "tools": None},
    {"id": "off_literal_think", "thinking": False, "text": "<think>not reasoning</think>answer", "tools": None},
    {"id": "call_after_content_off", "thinking": False,
     "text": "Looking it up." + call("lookup", ("city", "Paris")), "tools": TOOLS},
    {"id": "call_after_reasoning", "thinking": True,
     "text": "need the weather</think>Looking it up." + call("lookup", ("city", "Paris")), "tools": TOOLS},
    {"id": "call_directly_after_reasoning", "thinking": True,
     "text": "need the weather</think>" + call("lookup", ("city", "Paris")), "tools": TOOLS},
    {"id": "call_in_reasoning", "thinking": True,
     "text": "need the weather" + call("lookup", ("city", "Paris")), "tools": TOOLS},
    {"id": "two_calls", "thinking": False,
     "text": call("lookup", ("city", "Paris")) + "\n" + call("lookup", ("city", "Oslo"), ("n", "3")), "tools": TOOLS},
    {"id": "typed_params", "thinking": False,
     "text": call("lookup", ("city", "007"), ("n", "42"), ("flag", "true"), ("xs", "[1, 2, 3]"), ("obj", '{"a": 1}'),
                  ("x", "2.5")), "tools": TOOLS},
    {"id": "string_param_looks_json", "thinking": False,
     "text": call("lookup", ("city", "123"), ("code", '{"not": "parsed"}')), "tools": TOOLS},
    {"id": "bad_int", "thinking": False, "text": call("lookup", ("n", "many")), "tools": TOOLS},
    {"id": "multiline_value", "thinking": False,
     "text": call("lookup", ("code", "def f():\n    return 1\n")), "tools": TOOLS},
    {"id": "no_params", "thinking": False, "text": call("noargs"), "tools": TOOLS},
    {"id": "unknown_tool", "thinking": False, "text": call("other", ("a", "1")), "tools": TOOLS},
    {"id": "no_tools_declared", "thinking": False, "text": call("lookup", ("city", "Paris")), "tools": None},
    {"id": "bare_function_in_content", "thinking": False,
     "text": "Use it like <function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function> in your code.", "tools": TOOLS},
    {"id": "bare_function_after_think", "thinking": True,
     "text": "r</think><function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function>", "tools": TOOLS},
    {"id": "missing_fn_close", "thinking": False,
     "text": call("lookup", ("city", "Paris"), close_fn=False), "tools": TOOLS},
    {"id": "missing_call_close", "thinking": False,
     "text": call("lookup", ("city", "Paris"), close_call=False), "tools": TOOLS},
    {"id": "param_no_newlines", "thinking": False,
     "text": "<tool_call>\n<function=lookup>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>", "tools": TOOLS},
    {"id": "text_after_call", "thinking": False,
     "text": call("lookup", ("city", "Paris")) + "\nDone.", "tools": TOOLS},
    {"id": "call_text_not_a_call", "thinking": False,
     "text": "<tool_call> is the opening tag.", "tools": TOOLS},
]
