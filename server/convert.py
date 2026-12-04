"""Request conversion: OpenAI / Anthropic messages -> template messages, tools, sampling resolution, prompt building."""
import asyncio
import json
import logging
import math
import secrets
from dataclasses import dataclass, field


log = logging.getLogger("dgxi")


class BadRequest(ValueError):
    status = 400

    def __init__(self, msg, code=None, param=None):
        super().__init__(msg)
        self.code = code
        self.param = param


class ServerBusy(BadRequest):
    """review fixes (M2): admission refused (too many requests queued or being prepared): HTTP 503 / Anthropic 529, retryable. Only the
    qwen4_moe host's Admission raises it (server/engine_q4m.py)."""
    status = 503
    code = "overloaded"

    def __init__(self, msg):
        super().__init__(msg, code="overloaded")


async def run_cpu(host, fn, *args, **kw):
    """The expensive CPU work of a request (chat template, tokenisation) off the event loop. A host with an `admission` object (qwen4_moe,
    server/engine_q4m.py: concurrency limit + max_queue check before the work) goes through it; every other host is plain asyncio.to_thread."""
    adm = getattr(host, "admission", None)
    if adm is None:
        return await asyncio.to_thread(fn, *args, **kw)
    return await adm.run(fn, *args, **kw)


class RequestTimeout(BadRequest):
    """review 4 (H19): the request body stalled (no data for DGXI_BODY_IDLE_S seconds): HTTP 408."""
    status = 408


class PayloadTooLarge(BadRequest):
    """H1/C8: the request body is over the cap (HTTP 413)."""
    status = 413


def _obj(x, where):
    """H1/C13: a JSON object, else a 400 (instead of an AttributeError / TypeError 500)."""
    if not isinstance(x, dict):
        raise BadRequest(f"{where} must be an object")
    return x


def _str(x, where):
    if not isinstance(x, str):
        raise BadRequest(f"{where} must be a string")
    return x


def _text_of_parts(content, joiner, where):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BadRequest(f"{where}: content must be a string or a list of parts")
    out = []
    for p in content:
        if isinstance(p, str):
            out.append(p)
            continue
        _obj(p, f"{where}: content part")
        t = p.get("type")
        if t in ("text", "input_text"):
            out.append(_str(p.get("text", ""), f"{where}: text"))
        elif t in ("image", "image_url", "input_image", "document", "input_audio", "file"):
            raise BadRequest("text-only model: image, audio and document inputs are not supported")
        else:
            raise BadRequest(f"{where}: unsupported content part type {t!r}")
    return joiner.join(out)


def openai_messages(msgs):
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("messages must be a non-empty list", param="messages")
    out = []
    for i, m in enumerate(msgs):
        _obj(m, f"messages[{i}]")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise BadRequest(f"messages[{i}]: unsupported role {role!r}")
        msg = {"role": role, "content": _text_of_parts(m.get("content"), "", f"messages[{i}]")}
        if role == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or ""
        if role == "assistant" and m.get("tool_calls"):
            msg["tool_calls"] = _openai_history_calls(m["tool_calls"], i)
        rc = m.get("reasoning_content", m.get("reasoning"))
        if role == "assistant" and isinstance(rc, str):
            msg["reasoning_content"] = rc
        out.append(msg)
    return out


def _args_dict(v, where):
    if isinstance(v, dict):
        return v
    if v is None or v == "":
        return {}
    if isinstance(v, str):
        try:
            d = json.loads(v)
            if isinstance(d, dict):
                return d
        except ValueError:
            pass
    log.warning("%s: tool call arguments are not a JSON object; using {}: %.200r", where, v)
    return {}


def _openai_history_calls(calls, i):
    if not isinstance(calls, list):
        raise BadRequest(f"messages[{i}].tool_calls must be a list")
    out = []
    for j, c in enumerate(calls):
        f = c.get("function") if isinstance(c, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise BadRequest(f"messages[{i}].tool_calls[{j}]: function.name is required")
        out.append({"id": c.get("id", ""), "type": "function",
                    "function": {"name": f["name"], "arguments": _args_dict(f.get("arguments"), f"messages[{i}]")}})
    return out


def _tool_result_text(b, where):
    c = b.get("content")
    if c is None:
        text = ""
    elif isinstance(c, str):
        text = c
    elif isinstance(c, list):
        parts = []
        for x in c:
            t = x.get("type") if isinstance(x, dict) else None
            if t == "image":
                parts.append("[image omitted]")
            elif t == "document":
                parts.append("[document omitted]")
            elif isinstance(x, dict) and isinstance(x.get("text"), str):
                parts.append(x["text"])
            else:
                parts.append(json.dumps(x, ensure_ascii=False))
        text = "\n".join(parts)
    else:
        raise BadRequest(f"{where}: tool_result content must be a string or a list of blocks")
    return ("Error: " + text) if b.get("is_error") else text


def anthropic_messages(body):
    """-> (template messages, prefill text or None)."""
    out = []
    system = body.get("system")
    if system:
        if isinstance(system, str):
            s = system
        elif isinstance(system, list):
            s = "\n\n".join(_str(b.get("text", ""), "system block text") for b in system
                         if _obj(b, "system block").get("type") == "text")
        else:
            raise BadRequest("system must be a string or a list of text blocks")
        out.append({"role": "system", "content": s})
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("messages: field required (a non-empty list)")
    for i, m in enumerate(msgs):
        _obj(m, f"messages.{i}")
        role = m.get("role")
        if role == "system":
            # Claude Code sends extra system messages inside `messages` (the environment block). The template only allows
            # one system message at the start: a leading one is merged into it, a later one becomes user text, merged into
            # the previous user turn when there is one.
            s = _text_of_parts(m.get("content"), "\n\n", f"messages.{i}")
            if all(x["role"] == "system" for x in out):
                if out:
                    out[0]["content"] += "\n\n" + s
                else:
                    out.append({"role": "system", "content": s})
            elif out[-1]["role"] == "user":
                out[-1]["content"] += "\n\n" + s
            else:
                out.append({"role": "user", "content": s})
            continue
        if role not in ("user", "assistant"):
            raise BadRequest(f"messages.{i}.role: unexpected value {role!r}")
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": role, "content": c})
            continue
        if not isinstance(c, list):
            raise BadRequest(f"messages.{i}.content: must be a string or a list of blocks")
        texts, thinking, calls, results = [], [], [], []
        for b in c:
            _obj(b, f"messages.{i}.content block")
            t = b.get("type")
            if t == "text":
                texts.append(_str(b.get("text", ""), f"messages.{i}: text"))
            elif t == "tool_use" and role == "assistant":
                calls.append({"id": b.get("id", ""), "type": "function",
                              "function": {"name": b.get("name", ""),
                                           "arguments": _args_dict(b.get("input"), f"messages.{i}")}})
            elif t == "tool_result" and role == "user":
                # tool results come first, in order, before the rest of the user turn
                results.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""),
                                "content": _tool_result_text(b, f"messages.{i}")})
            elif t == "thinking":
                thinking.append(_str(b.get("thinking", ""), f"messages.{i}: thinking"))
            elif t == "redacted_thinking":
                pass
            elif t in ("image", "document"):
                raise BadRequest("text-only model: image and document blocks are not supported")
            elif t in ("tool_use", "tool_result"):
                raise BadRequest(f"messages.{i}: {t} blocks are only valid in "
                                 f"{'assistant' if t == 'tool_use' else 'user'} turns")
            elif t in ("server_tool_use", "web_search_tool_result"):
                raise BadRequest(f"messages.{i}: server tools ({t}) are not supported")
            else:
                raise BadRequest(f"messages.{i}.content: unsupported block type {t!r}")
        out += results
        if results and not texts:
            continue
        msg = {"role": role, "content": "\n\n".join(texts)}
        if role == "assistant" and thinking:
            msg["reasoning_content"] = "\n\n".join(thinking)
        if calls:
            msg["tool_calls"] = calls
        out.append(msg)
    prefill = None
    if out[-1]["role"] == "assistant":
        if out[-1].get("tool_calls"):
            raise BadRequest("the final assistant message (a prefill) cannot contain tool_use blocks")
        prefill = out.pop()["content"]
        if not out:
            raise BadRequest("messages: need at least one message before the final assistant prefill")
    return out, prefill


def anthropic_tools_as_openai(tools):
    """Anthropic tool definitions -> the OpenAI function form the chat template renders (used for token counting)."""
    out = []
    for t in tools or []:
        _obj(t, "tools[]")
        if "input_schema" in t or "name" in t and "type" not in t or t.get("type") == "custom":
            out.append({"type": "function", "function": {"name": t.get("name"), "description": t.get("description", ""),
                                                         "parameters": t.get("input_schema", {})}})
        else:
            out.append({"type": "function", "function": {"name": t.get("name", t.get("type")), "description": "",
                                                         "parameters": {}}})
    return out


@dataclass
class ToolSpec:
    tools: list = None  # rendered by the template (None: not rendered)
    by_name: dict = field(default_factory=dict)  # name -> OpenAI function dict
    parse: bool = False  # run the tool-call parser on the output
    forced_prefix: str = ""  # appended to the prompt; the parser sees it as already generated
    parallel: bool = True


def _tool_spec(tools, choice, parallel):
    """tools: OpenAI-form list; choice: "none" | "auto" | "required" | ("named", name)."""
    if not tools:
        if choice not in ("none", "auto"):
            raise BadRequest("tool_choice requires tools", param="tool_choice")
        return ToolSpec()
    by_name = {}
    for j, t in enumerate(tools):
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or t.get("type", "function") != "function" or not isinstance(f.get("name"), str) \
                or not f["name"]:
            raise BadRequest(f'tools[{j}]: expected {{"type": "function", "function": {{"name": ...}}}}', param="tools")
        by_name[f["name"]] = f
    if choice == "none":
        return ToolSpec()
    spec = ToolSpec(tools=tools, by_name=by_name, parse=True, parallel=parallel)
    if choice == "required":
        # 7.4: end at "<function", not "<function=": the model writes "=get" / "=read" ... as ONE token, so a prompt
        # ending in a lone "=" token is off-distribution and gave invented names (e.g. "call_54f9..." for get_weather).
        spec.forced_prefix = "<tool_call>\n<function"
    elif isinstance(choice, tuple):
        if choice[1] not in by_name:
            raise BadRequest(f"tool_choice names an unknown tool {choice[1]!r}", param="tool_choice")
        spec.forced_prefix = f"<tool_call>\n<function={choice[1]}>\n"
    return spec


def openai_tool_spec(body):
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise BadRequest("tools must be a list", param="tools")
    tc = body.get("tool_choice")
    if tc is None:
        choice = "auto"
    elif tc in ("none", "auto", "required"):
        choice = tc
    elif isinstance(tc, dict) and isinstance(tc.get("function"), dict) and isinstance(tc["function"].get("name"), str):
        choice = ("named", tc["function"]["name"])
    else:
        raise BadRequest('tool_choice must be none, auto, required or {"type": "function", "function": {"name": ...}}',
                         param="tool_choice")
    return _tool_spec(tools, choice, body.get("parallel_tool_calls", True) is not False)


def anthropic_tool_spec(body):
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise BadRequest("tools must be a list")
    tc = body.get("tool_choice") or {"type": "auto"}
    if not isinstance(tc, dict):
        raise BadRequest("tool_choice must be an object")
    typ = tc.get("type")
    if typ in ("auto", "none"):
        choice = typ
    elif typ == "any":
        choice = "required"
    elif typ == "tool" and isinstance(tc.get("name"), str):
        choice = ("named", tc["name"])
    else:
        raise BadRequest("tool_choice.type must be auto, any, tool (with a name) or none")
    return _tool_spec(anthropic_tools_as_openai(tools) if tools else None, choice,
                      not tc.get("disable_parallel_tool_use"))


def thinking_kwargs(mode):
    if mode == "on":
        return {"enable_thinking": True}
    if mode == "off":
        return {"enable_thinking": False}
    return {}


def build_prompt(template, messages, prefill=None, tools=None, suffix="", **kw):
    """-> (prompt_text, ids, start_reasoning). suffix: the forced tool_choice prefix (thinking is off then)."""
    return template.build_prompt(messages, prefill=prefill, tools=tools, suffix=suffix, **kw)  # token-exact segments (server/template_q4m.py)


def _num(body, k, typ=float):
    v = body.get(k)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest(f"{k} must be a number", param=k)
    try:
        finite = math.isfinite(v)  # H1/C10: JSON NaN / Infinity parse as floats
    except OverflowError:  # an int too big for a float
        finite = False
    if not finite:
        raise BadRequest(f"{k} must be a finite number", param=k)
    try:
        return typ(v)
    except OverflowError:
        raise BadRequest(f"{k} is out of range", param=k)


FLT_MAX = 3.4028234663852886e38  # review fixes (M4): the engine's sampling parameters are C++ floats; nanobind casts a double without a range check
FLT_MIN = 1.1754943508222875e-38  # smallest normal float32: below it a value is subnormal (division by it overflows)
GREEDY_BELOW = 1e-4  # review fixes (M4): a temperature in [FLT_MIN, 1e-4) is greedy to every digit (logit / T overflows float32 near 1e-36)


def _strict_sampling(temp, top_k, top_p, min_p, rep, pres, freq, body):
    """review fixes (M4), qwen4_moe only (cfg.strict_sampling): everything the engine would reject late or turn into NaN is a 400 here.
    Returns the (possibly clamped) values."""
    if temp > FLT_MAX:
        raise BadRequest("temperature is out of range", param="temperature")
    if 0 < temp < FLT_MIN:
        raise BadRequest("temperature must be 0 or at least 1.1754944e-38 (subnormal values overflow the logit scaling)", param="temperature")
    if temp < GREEDY_BELOW:
        temp = 0.0
    if top_p < FLT_MIN:
        raise BadRequest("top_p must be in (0, 1] and not subnormal", param="top_p")
    raw_k = body.get("top_k")
    if isinstance(raw_k, float) and raw_k != int(raw_k):
        raise BadRequest("top_k must be an integer", param="top_k")
    if not (1e-3 <= rep <= 1e3):
        raise BadRequest("repetition_penalty must be in [0.001, 1000]", param="repetition_penalty")
    for name, v in (("presence_penalty", pres), ("frequency_penalty", freq)):
        if not -2.0 <= v <= 2.0:
            raise BadRequest(f"{name} must be in [-2, 2]", param=name)
    return temp, top_k, top_p, min_p, rep, pres, freq


def resolve_sampling(cfg, body):
    gd = cfg.gen_defaults
    temp = _num(body, "temperature")
    temp = gd.get("temperature", 1.0) if temp is None else temp
    top_p = _num(body, "top_p")
    top_p = gd.get("top_p", 1.0) if top_p is None else top_p
    top_k = _num(body, "top_k", int)
    top_k = gd.get("top_k", 0) if top_k is None else top_k
    min_p = _num(body, "min_p")
    min_p = gd.get("min_p", 0.0) if min_p is None else min_p
    rep = _num(body, "repetition_penalty")
    rep = gd.get("repetition_penalty", 1.0) if rep is None else rep
    pres = _num(body, "presence_penalty")
    pres = gd.get("presence_penalty", 0.0) if pres is None else pres
    freq = _num(body, "frequency_penalty")
    freq = gd.get("frequency_penalty", 0.0) if freq is None else freq
    if temp < 0:
        raise BadRequest("temperature must be >= 0", param="temperature")
    if not (0 < top_p <= 1):
        raise BadRequest("top_p must be in (0, 1]", param="top_p")
    if top_k < 0:
        top_k = 0
    if top_k > 2**31 - 1:  # the engine's top_k is a C++ int
        raise BadRequest("top_k must be at most 2147483647", param="top_k")
    if not (0 <= min_p <= 1):
        raise BadRequest("min_p must be in [0, 1]", param="min_p")
    if rep <= 0:
        raise BadRequest("repetition_penalty must be > 0", param="repetition_penalty")
    if getattr(cfg, "strict_sampling", False):  # qwen4_moe: the engine's float checks, at the server (400 instead of a late 500 / NaN)
        temp, top_k, top_p, min_p, rep, pres, freq = _strict_sampling(temp, top_k, top_p, min_p, rep, pres, freq, body)
    pen = rep != 1.0 or pres != 0.0 or freq != 0.0
    seed = body.get("seed")
    if temp == 0:  # greedy: the truncation knobs do not apply
        top_k, top_p, min_p = 0, 1.0, 0.0
        seed = 0 if seed is None else seed
    elif seed is None:
        seed = secrets.randbits(63)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise BadRequest("seed must be an integer", param="seed")
    sp = dict(temperature=float(temp), top_k=int(top_k), top_p=float(top_p), min_p=float(min_p),
              repetition_penalty=float(rep), presence_penalty=float(pres), frequency_penalty=float(freq),
              seed=int(seed) & ((1 << 64) - 1))
    return sp, pen


def stop_strings_of(v, name="stop"):
    if v is None:
        return []
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or not all(isinstance(s, str) for s in v):
        raise BadRequest(f"{name} must be a string or a list of strings", param=name)
    if len(v) > 16:
        raise BadRequest(f"at most 16 {name} strings", param=name)
    return [s for s in v if s]


def stop_ids_of(cfg, extra):
    ids = list(cfg.eos_ids)
    if extra is not None and not isinstance(extra, list):
        raise BadRequest("stop_token_ids must be a list of integers", param="stop_token_ids")
    for x in extra or []:
        if not isinstance(x, int) or isinstance(x, bool):
            raise BadRequest("stop_token_ids must be integers", param="stop_token_ids")
        if x not in ids:
            ids.append(x)
    if len(ids) > 16:
        raise BadRequest("at most 16 stop token ids (EOS included)", param="stop_token_ids")
    return ids


def check_prompt(cfg, P, api="openai"):
    """A prompt must leave room for one generated token: P <= max_seq - 1.
    api "anthropic": Anthropic's own wording, `prompt is too long: {P} tokens > {limit} maximum`. Claude Code matches it
    (2.1.334: /^prompt is too long: \\d+ tokens > \\d+ maximum$/ on error.message, and its reactive compaction parses the two
    numbers), so a client that overflows compacts instead of failing. OpenAI keeps code context_length_exceeded."""
    if P == 0:
        raise BadRequest("the prompt is empty")
    if P >= cfg.max_seq:
        if api == "anthropic":
            raise BadRequest(f"prompt is too long: {P} tokens > {cfg.max_seq - 1} maximum", code="context_length_exceeded")
        raise BadRequest(f"This model's maximum context length is {cfg.max_seq} tokens and a prompt may use at most "
                         f"{cfg.max_seq - 1} of them; your prompt has {P} tokens. Please reduce the length of the messages.",
                         code="context_length_exceeded")


def check_max_tokens(max_tokens, param="max_tokens"):
    """review 4 (M4 / L8): the type check of the token limit, cheap enough to run before the prompt is built; `param` names the request field."""
    if max_tokens is None:
        return
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise BadRequest(f"{param} must be a positive integer", param=param)


def max_new_of(cfg, P, max_tokens, param="max_tokens"):
    room = cfg.max_seq - P + 1
    check_max_tokens(max_tokens, param)
    if max_tokens is None:
        return room
    return min(max_tokens, room)


TEMPLATE_KWARGS = {"enable_thinking": bool, "preserve_thinking": bool, "reasoning_effort": str}  # what the chat template reads
# names the render call passes itself (ChatTemplate.render / build_prompt arguments): a request must not shadow them
RESERVED_TEMPLATE_KWARGS = {"messages", "tools", "documents", "add_generation_prompt", "prefill", "suffix", "template",
                            "bos_token", "eos_token", "pad_token", "unk_token", "additional_special_tokens"}


def template_kwargs(ctk):
    """H1/C10: validate the request's chat_template_kwargs. Reserved names (the render's own arguments) give 400; the known
    template variables are type-checked; any other key is dropped with a warning (vLLM-like) and never reaches the template."""
    if ctk is None:
        return {}
    if not isinstance(ctk, dict):
        raise BadRequest("chat_template_kwargs must be an object", param="chat_template_kwargs")
    out = {}
    for k, v in ctk.items():
        if k in RESERVED_TEMPLATE_KWARGS:
            raise BadRequest(f"chat_template_kwargs: {k!r} is reserved", param="chat_template_kwargs")
        if k not in TEMPLATE_KWARGS:
            log.warning("chat_template_kwargs: ignoring unsupported key %r", k)
            continue
        if not isinstance(v, TEMPLATE_KWARGS[k]):
            raise BadRequest(f"chat_template_kwargs.{k} must be a {TEMPLATE_KWARGS[k].__name__}", param="chat_template_kwargs")
        out[k] = v
    return out
