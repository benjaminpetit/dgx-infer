"""Chat template rendering with jinja2 configured exactly as transformers configures it (apply_chat_template)."""
import json
import os
from datetime import datetime

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment


class TemplateError(ValueError):
    pass


def _raise(msg):
    raise TemplateError(msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _strftime_now(fmt):
    return datetime.now().strftime(fmt)


class ChatTemplate:
    def __init__(self, model_dir, tok):
        path = os.path.join(model_dir, "chat_template.jinja")
        if os.path.exists(path):
            self.source = open(path).read()
        else:
            self.source = tok.config.get("chat_template")
            if not self.source:
                raise RuntimeError("no chat template (chat_template.jinja or tokenizer_config.json)")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = _strftime_now
        self.tmpl = env.from_string(self.source)
        self.tok = tok
        self.supports_reasoning_effort = "reasoning_effort" in self.source
        self.special = {
            "bos_token": tok.bos_token, "eos_token": tok.eos_token, "pad_token": tok.pad_token, "unk_token": tok.unk_token,
            "additional_special_tokens": tok.additional_special_tokens,
        }

    def render(self, messages, tools=None, add_generation_prompt=True, **kw):
        ctx = dict(self.special)
        ctx.update(kw)
        try:
            return self.tmpl.render(messages=messages, tools=tools, documents=None, add_generation_prompt=add_generation_prompt,
                                    **ctx)
        except TemplateError:
            raise
        except jinja2.TemplateError as ex:
            raise TemplateError(str(ex)) from ex

    def prompt_ids(self, messages, tools=None, add_generation_prompt=True, **kw):
        return self.tok.encode(self.render(messages, tools, add_generation_prompt, **kw))


def starts_in_reasoning(prompt_text):
    """True iff after the last '<|im_start|>assistant' the prompt opens a <think> block it does not close."""
    i = prompt_text.rfind("<|im_start|>assistant")
    if i < 0:
        return False
    tail = prompt_text[i:]
    return "<think>" in tail and "</think>" not in tail
