"""Chat protocol of qwen4_moe (docs/qwen4_plan.md 5.2).

Two renderers of the same protocol:
  Qwen4Encoder   a port of the checkpoint's reference segment encoder (third_party/ref_qwen4/hf_lil/encoding_qwen4.py, pure
                 Python), without the training labels. It yields segments tagged allow_special; tokenising each segment on its
                 own (server/tokenizer_q4m.py:Tok4.encode_segments) gives the reference token ids, in which user text can never
                 become a control token. This is what the server tokenises.
  jinja          the checkpoint's tokenizer-compat/chat_template.jinja (a string; `{% generation %}` is a no-op extension here),
                 kept as a cross-check (ChatTemplate4.render_jinja): its text equals the encoder's, but re-tokenising a string
                 does not reproduce the encoder's ids when user text contains control strings.
ChatTemplate4.render() returns the encoder's text (so text and ids describe the same prompt)."""
import copy
import json
import os
from collections import namedtuple

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

from server.template import TemplateError, _raise, _strftime_now, _tojson

Seg = namedtuple("Seg", "text allow_special")
# vision (server/vision_q4m.py): the segment of an image content part that carries a request's image reference (`_img`, an int index made by
# the q4m front ends). Same text / flags as the reference's image segment; ChatTemplate4.build_prompt_images turns it back into a plain Seg
# and reads the order of appearance from it (the order of the tool results is changed by the encoder, so message order is not image order).
ImgSeg = namedtuple("ImgSeg", "text allow_special ref")

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"

EFFORTS = ("xhigh", "high", "low", "off")
# (enable_thinking, reasoning_effort) -> effective effort; a missing / None entry is a conflict
THINKING_MAPPING = {
    (None, None): "high", (None, "off"): "off", (None, "low"): "low", (None, "high"): "high", (None, "xhigh"): "xhigh",
    (False, None): "off", (False, "off"): "off", (False, "low"): None, (False, "high"): None, (False, "xhigh"): None,
    (True, None): "high", (True, "off"): None, (True, "low"): "low", (True, "high"): "high", (True, "xhigh"): "xhigh",
}


class Qwen4Encoder:
    """Port of encoding_qwen4.Qwen4ChatEncoder.encode (training labels, tags and the tokenizer plumbing dropped; the segment
    texts, their order and their allow_special flags are the reference's). Errors are ValueError, as in the reference."""
    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")

    def __init__(self):
        self.strict_arguments = True
        self.reorder_tool_results = True

    @staticmethod
    def normalize_thinking_controls(enable_thinking=None, reasoning_effort=None):
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(f"unsupported enable_thinking value: {enable_thinking!r}, expected True, False, or None")
        if reasoning_effort is not None and reasoning_effort not in EFFORTS:
            raise ValueError(f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {EFFORTS}")
        eff = THINKING_MAPPING.get((enable_thinking, reasoning_effort))
        if eff is None:
            raise ValueError(f"conflict thinking settings: enable_thinking={enable_thinking} reasoning_effort={reasoning_effort}")
        return eff

    def normalize_messages(self, messages, preserve_thinking=True):
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None")
        if preserve_thinking is None:
            preserve_thinking = True
        msgs = copy.deepcopy(messages)
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m["role"] not in self.SUPPORTED_ROLES:
                raise ValueError(f"unsupported message role: {m['role']!r}, expected {self.SUPPORTED_ROLES}")
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]
        if not preserve_thinking:
            # a tool or system message does not begin a new user task; with no user turn all reasoning is kept
            last_user = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"), -1)
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []
        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def encode(self, messages, tools=None, *, add_generation_prompt=False, enable_thinking=None, reasoning_effort=None,
               preserve_thinking=True):
        effort = self.normalize_thinking_controls(enable_thinking, reasoning_effort)
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)
        segs = []
        tools_norm = self._normalize_tools(tools)
        msgs.insert(0, {"role": "system", "content": f"Reasoning effort is set to {effort}."})  # the system turn is always there
        tools_target = None
        if tools_norm:
            tools_target = 0  # msgs[0] is a system message now
        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                self._render_system(segs, m, tools_norm if i == tools_target else None)
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                self._render_assistant(segs, m)
            elif role == "tool":
                self._render_tool(segs, m)
            else:
                raise ValueError(f"unsupported message role: {role!r}, expected {self.SUPPORTED_ROLES}")
        if add_generation_prompt:
            self._sp(segs, f"{IM_START}assistant\n")
            self._sp(segs, THINK_O)  # no padding newline
            if effort == "off":
                self._sp(segs, THINK_C)
        return segs

    def render_string(self, messages, tools=None, **kw):
        return "".join(s.text for s in self.encode(messages, tools, **kw))

    # ---- segments
    @staticmethod
    def _sp(segs, text):
        if text:
            segs.append(Seg(text, True))

    @staticmethod
    def _dt(segs, text):
        if text:
            segs.append(Seg(text, False))

    def _render_system(self, segs, m, tools_norm):
        self._sp(segs, f"{IM_START}system\n")
        content_segs = []
        self._render_content(content_segs, m.get("content"))
        segs.extend(content_segs)
        if tools_norm:
            if any(s.text for s in content_segs):
                self._sp(segs, "\n\n")
            self._render_tools_block(segs, tools_norm)
        self._sp(segs, f"{IM_END}\n")

    def _render_user(self, segs, m):
        self._sp(segs, f"{IM_START}user\n")
        self._render_content(segs, m.get("content"))
        self._sp(segs, f"{IM_END}\n")

    def _render_tool(self, segs, m):
        self._sp(segs, f"{IM_START}tool\n")
        self._render_content(segs, m.get("content"))
        self._sp(segs, f"\n{IM_END}\n")

    def _render_assistant(self, segs, m):
        self._sp(segs, f"{IM_START}assistant\n")
        content = m.get("content")
        reasoning = m.get("reasoning_content")
        tool_calls = m.get("tool_calls") or []
        content_block = []
        self._render_content(content_block, content)
        # canonicalise the outer data-text boundaries of the content (stopping at the first control / media segment)
        for k, s in enumerate(content_block):
            if not s.text:
                continue
            if s.allow_special:
                break
            content_block[k] = Seg(s.text.lstrip(), False)
            if content_block[k].text:
                break
        for k in range(len(content_block) - 1, -1, -1):
            s = content_block[k]
            if not s.text:
                continue
            if s.allow_special:
                break
            content_block[k] = Seg(s.text.rstrip(), False)
            if content_block[k].text:
                break
        reasoning_text = self._reasoning_to_text(reasoning).strip()
        self._sp(segs, THINK_O)  # every historical assistant turn has exactly one tight think block
        self._dt(segs, reasoning_text)
        self._sp(segs, THINK_C)
        segs.extend(content_block)
        for tc in tool_calls:
            segs.extend(self._tool_call_segments(tc))
        self._sp(segs, IM_END)
        self._sp(segs, "\n")

    def _tool_call_segments(self, tc):
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        # the whole body between the two control tokens is one data segment (the reference's choice: continuous BPE inside it)
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(("<parameter=", self._as_text(k), ">\n", self._as_text(v), "\n</parameter>\n"))
        body.append("</function>\n")
        return [Seg(f"{TOOL_CALL_O}\n", True), Seg("".join(body), False), Seg(TOOL_CALL_C, True)]

    @staticmethod
    def _tool_call_id_index(tool_calls):
        index = {}
        if not isinstance(tool_calls, list):
            return index
        for position, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            call_id = tool_call.get("id")
            if call_id is None:
                continue
            key = str(call_id)
            if key in index:
                continue
            function = tool_call.get("function")
            name = function.get("name") if isinstance(function, dict) else tool_call.get("name")
            index[key] = (position, name)
        return index

    def _reorder_tool_results(self, messages):
        """Each run of consecutive tool messages is put in the order of the preceding assistant's tool_calls (matched by
        tool_call_id == tool_calls[].id); a run with a missing / unknown id stays as it is."""
        out = []
        id_index = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = self._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run, off, unresolved = [], 0, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    pos, name = matched
                    run.append((pos, off, tm, name))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved["tool"] = name
                        if "name" in resolved:
                            resolved["name"] = name
                    out.append(resolved)
        return out

    @staticmethod
    def _tc_fields(tc):
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments):
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError:
                if self.strict_arguments:
                    raise ValueError(f"tool arguments not valid JSON: {arguments!r}")
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                elif self.strict_arguments:
                    raise ValueError(f"list argument element must be dict, got {item!r}")
            return pairs
        if self.strict_arguments:
            raise ValueError(f"unsupported arguments type: {type(arguments)}")
        return [("", arguments)]

    @staticmethod
    def _as_text(v):
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning):
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(self, segs, tools_norm):
        self._sp(segs, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                       "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
        for t in tools_norm:
            self._dt(segs, json.dumps(t, ensure_ascii=False))
            self._sp(segs, "\n")
        self._sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")
        self._sp(segs, f"{TOOL_CALL_O}\n")
        self._dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
        self._sp(segs, TOOL_CALL_C)

    @staticmethod
    def _normalize_tools(tools):
        if not tools:
            return []
        out = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    def _render_content(self, segs, content):
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segs, part)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    self._dt(segs, part.get("text", ""))
                elif ptype in ("image", "image_url"):
                    if part.get("_img") is None:
                        self._sp(segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}")
                    else:  # a q4m front-end image reference: same text, tagged with its index (see ImgSeg)
                        segs.append(ImgSeg(f"{VISION_START}{IMAGE_PAD}{VISION_END}", True, part["_img"]))
                elif ptype in ("video", "video_url"):
                    self._sp(segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}")
                elif ptype in ("audio", "audio_url"):
                    self._sp(segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}")
                else:
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._dt(segs, self._as_text(content))


class _GenerationTag(jinja2.ext.Extension):
    """`{% generation %}...{% endgeneration %}` (HF's assistant-mask tag): the body renders as it is. The server needs no mask."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_pass"), [], [], body).set_lineno(lineno)

    def _pass(self, caller):
        return caller()


def find_template(model_dir):
    for d in (os.path.join(model_dir, "tokenizer-compat"), model_dir):
        p = os.path.join(d, "chat_template.jinja")
        if os.path.exists(p):
            return p
    return None


class ChatTemplate4:
    """render, prompt_ids, tok, supports_reasoning_effort, and build_prompt, which server/convert.py:build_prompt calls
    (token-exact segments instead of re-tokenising a string)."""
    supports_reasoning_effort = True
    # OpenAI clients send "none" / "minimal" / "low" / "medium" / "high" (medium is the usual default). The model knows
    # off / low / high / xhigh, so map the OpenAI-only names to the nearest level instead of failing the request.
    EFFORT_ALIASES = {"none": "off", "minimal": "low", "medium": "high"}

    def __init__(self, model_dir, tok):
        self.tok = tok
        self.encoder = Qwen4Encoder()
        path = find_template(model_dir)
        self.source = open(path).read() if path else None
        self.tmpl = None
        self.env = None
        if self.source:
            env = self.env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=[jinja2.ext.loopcontrols, _GenerationTag])
            env.filters["tojson"] = _tojson
            env.globals["raise_exception"] = _raise
            env.globals["strftime_now"] = _strftime_now
            self.tmpl = env.from_string(self.source)

    # ---- encoder route (what the server uses)
    def _controls(self, kw):
        """The template kwargs the protocol reads: enable_thinking, reasoning_effort, preserve_thinking."""
        eff = kw.get("reasoning_effort")
        eff = self.EFFORT_ALIASES.get(eff, eff) if isinstance(eff, str) else eff
        return dict(enable_thinking=kw.get("enable_thinking"), reasoning_effort=eff, preserve_thinking=kw.get("preserve_thinking", True))

    def segments(self, messages, tools=None, add_generation_prompt=True, **kw):
        try:
            return self.encoder.encode(messages, tools, add_generation_prompt=add_generation_prompt, **self._controls(kw))
        except TemplateError:
            raise
        except ValueError:
            raise
        except (KeyError, TypeError, AttributeError) as ex:  # a malformed message / tool the reference would also choke on
            raise TemplateError(f"{type(ex).__name__}: {ex}") from ex

    def render(self, messages, tools=None, add_generation_prompt=True, **kw):
        return "".join(s.text for s in self.segments(messages, tools, add_generation_prompt, **kw))

    def prompt_ids(self, messages, tools=None, add_generation_prompt=True, **kw):
        return self.tok.encode_segments(self.segments(messages, tools, add_generation_prompt, **kw))

    def effort(self, **kw):
        c = self._controls(kw)
        return self.encoder.normalize_thinking_controls(c["enable_thinking"], c["reasoning_effort"])

    def _build_segments(self, messages, prefill, tools, suffix, kw):
        """-> (segments, start_reasoning) of build_prompt."""
        if suffix:
            kw = {k: v for k, v in kw.items() if k != "reasoning_effort"}
            kw["enable_thinking"] = False
        segs = self.segments(messages, tools, True, **kw)
        start_reasoning = self.effort(**kw) != "off"  # the prompt ends in an open <think>
        if prefill is not None or suffix:
            if start_reasoning:
                segs.append(Seg(THINK_C, True))  # an empty thinking block, as the reference renders history turns
            if prefill:
                segs.append(Seg(prefill, False))
            if suffix:
                if suffix.startswith(f"{TOOL_CALL_O}\n"):  # as the reference's tool-call segments: control token, then data
                    segs.append(Seg(f"{TOOL_CALL_O}\n", True))
                    suffix = suffix[len(TOOL_CALL_O) + 1:]
                segs.append(Seg(suffix, False))
            start_reasoning = False
        return segs, start_reasoning

    def build_prompt(self, messages, prefill=None, tools=None, suffix="", **kw):
        """-> (prompt_text, ids, start_reasoning); server/convert.py:build_prompt for this model. suffix: the forced
        tool_choice prefix (`<tool_call>\\n<function=NAME>\\n`): thinking is off then, so an explicit reasoning_effort is dropped
        rather than reported as a conflict."""
        segs, start_reasoning = self._build_segments(messages, prefill, tools, suffix, kw)
        text = "".join(s.text for s in segs)
        return text, self.tok.encode_segments(segs), start_reasoning

    def build_prompt_images(self, messages, prefill=None, tools=None, suffix="", **kw):
        """build_prompt for messages whose content parts carry image references (`{"type": "image", "_img": i}`, server/vision_api_q4m.py):
        -> (prompt_text, ids, start_reasoning, order). ids hold ONE <|image_pad|> per image, as the reference chat encoder renders them;
        order = the `_img` index of each of those pads, in prompt order."""
        segs, start_reasoning = self._build_segments(messages, prefill, tools, suffix, kw)
        order = [s.ref for s in segs if isinstance(s, ImgSeg)]
        plain = [Seg(s.text, s.allow_special) if isinstance(s, ImgSeg) else s for s in segs]
        return "".join(s.text for s in plain), self.tok.encode_segments(plain), start_reasoning, order

    # ---- jinja route (cross-check)
    def render_jinja(self, messages, tools=None, add_generation_prompt=True, **kw):
        if self.tmpl is None:
            raise RuntimeError("no chat_template.jinja")
        ctx = {k: v for k, v in kw.items() if k in ("enable_thinking", "reasoning_effort", "preserve_thinking")}
        try:
            return self.tmpl.render(messages=messages, tools=tools, documents=None, add_generation_prompt=add_generation_prompt,
                                    **ctx)
        except TemplateError:
            raise
        except jinja2.TemplateError as ex:
            raise TemplateError(str(ex)) from ex
