"""Image content in the three front ends of qwen4_moe (docs/qwen4_vision_plan.md). `host.vision` is a VisionFront, attached by
server/engine_q4m.py:q4m_front_end_hooks; a host without that attribute refuses image parts.

The shared handlers call, when `host.vision` exists:
    messages, job = vision.openai_messages(body)              chat completions   (job is None when the request has no image: messages are then
    messages, prefill, job = vision.anthropic_messages(body)  /v1/messages         exactly what server/convert.py returns)
    messages, job = vision.responses_messages(body)           /v1/responses
and, for a request with a job, run `job.build_prompt` (same signature and return value as convert.build_prompt) instead of convert.build_prompt in the
admission-controlled worker thread: the images are fetched / decoded / preprocessed there, the template renders them, and the prompt comes back
with every <|image_pad|> expanded to the image's token count and `.images` = [(offset, grid_h, grid_w, key, pixels), ...] (Q4mPrompt).

Accepted shapes
  OpenAI chat    content parts {"type": "image_url", "image_url": {"url": <data: URL | http(s) URL>, "detail": ...}} ("detail" is ignored; image_url may
                 also be a bare string) in system / user / assistant / tool messages (the reference encoder renders an image part the same way in all of them)
  Anthropic      {"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}} and {"type": "image", "source": {"type": "url", "url": ...}}
                 in user turns, also inside tool_result content (the encoder renders images in tool messages)
  Responses      {"type": "input_image", "image_url": <string | {"url": ...}>, "detail": ...} in user messages
  Rejected (400) video parts, audio / file / document parts, images in an Anthropic assistant turn or system block, file_id / file sources, logprobs with images.
Text parts around images stay separate parts (the reference encoder tokenises each part as its own segment); a message without an image is converted exactly
as before."""
import hashlib
import re
import secrets

from server.convert import (BadRequest, anthropic_messages as shared_anthropic_messages, openai_messages as shared_openai_messages)
from server.vision_q4m import IMAGE_PAD, VISION_END, VISION_START, VisionService

IMAGE_TYPES = ("image_url", "image", "input_image")
VIDEO_TYPES = ("video", "video_url", "input_video")
OTHER_MEDIA = ("audio", "audio_url", "input_audio", "file", "input_file", "document")


class Q4mPrompt(list):
    """Prompt ids with the images that go with them. A list subclass, so every consumer of the ids (len, np.asarray, snap_points) sees plain ids."""
    images = ()


def _media_check(t, where):
    if t in VIDEO_TYPES:
        raise BadRequest(f"{where}: video input is not supported by this server (still images only)", code="unsupported_media")
    if t in OTHER_MEDIA:
        raise BadRequest(f"{where}: {t} input is not supported by this server (still images only)", code="unsupported_media")


class VisionJob:
    """The images of one request, in source order; built by the parsers, run by build_prompt in the worker thread."""

    def __init__(self, front, api, count_only=False):
        self.front = front
        self.api = api
        self.count_only = count_only
        self.sources = []  # (kind, value) per image reference; the template parts carry the index

    def add(self, kind, value, where):
        lim = self.front.svc.limits
        if len(self.sources) >= lim.max_count:
            raise BadRequest(f"{where}: at most {lim.max_count} images per request (--image-max-count)", code="too_many_images")
        self.sources.append((kind, value))
        return len(self.sources) - 1

    def _too_long(self, n):
        cfg = self.front.host.cfg
        if self.api == "anthropic":
            return BadRequest(f"prompt is too long: {n} tokens > {cfg.max_seq - 1} maximum", code="context_length_exceeded")
        return BadRequest(f"This model's maximum context length is {cfg.max_seq} tokens and a prompt may use at most {cfg.max_seq - 1} of them; "
                          f"the images alone need {n} tokens. Please reduce the number or size of the images.", code="context_length_exceeded")

    def build_prompt(self, template, messages, prefill=None, tools=None, suffix="", **kw):
        """convert.build_prompt for a request with images -> (prompt_text, Q4mPrompt, start_reasoning)."""
        svc = self.front.svc
        why = svc.refusal()
        if why:
            raise BadRequest(why, code="images_unavailable")
        # the template first: a chat-template error (a 400) must not cost the decode of up to 16 images
        text, ids, start_reasoning, order = template.build_prompt_images(messages, prefill=prefill, tools=tools, suffix=suffix, **kw)
        pads = [i for i, t in enumerate(ids) if t == IMAGE_PAD]
        if len(pads) != len(order):  # user text can never become a control token, so this is a bug, not a request problem
            raise RuntimeError(f"internal error: {len(pads)} <|image_pad|> in the prompt for {len(order)} images")
        cfg = self.front.host.cfg
        cap = getattr(svc.limits, "max_tokens", 0)
        done, procs, total = {}, [], 0
        for idx in order:
            kind, value = self.sources[idx]
            data = svc.load_source(kind, value)
            dkey = hashlib.blake2b(data, digest_size=16).digest()
            p = done.get(dkey)
            if p is None:
                p = svc.process_bytes(data, with_pixels=not self.count_only)
                done[dkey] = p
            procs.append(p)
            total += p.n_tokens
            if cap and total > cap:
                raise BadRequest(f"the images need {total} tokens; at most {cap} per request (--image-max-tokens)", code="too_many_image_tokens")
            if total >= cfg.max_seq and not self.count_only:  # review 4 (L9): counting tokens is allowed to exceed the context
                raise self._too_long(total)
        out, offs, prev = [], [], 0
        for pos, p in zip(pads, procs):
            if not (pos > 0 and ids[pos - 1] == VISION_START and pos + 1 < len(ids) and ids[pos + 1] == VISION_END):
                raise RuntimeError("internal error: <|image_pad|> is not wrapped in <|vision_start|> / <|vision_end|>")
            out.extend(ids[prev:pos])
            offs.append(len(out))
            out.extend([IMAGE_PAD] * p.n_tokens)
            prev = pos + 1
        out.extend(ids[prev:])
        prompt = Q4mPrompt(out)
        prompt.images = [] if self.count_only else [p.as_engine_tuple(o) for p, o in zip(procs, offs)]
        return text, prompt, start_reasoning


class VisionFront:
    def __init__(self, host, svc=None):
        self.host = host
        self.svc = svc or VisionService(host.cfg.model)

    # ---- OpenAI chat completions
    def openai_messages(self, body):
        msgs = body.get("messages")
        job = None
        parts_of = {}
        if isinstance(msgs, list):
            for i, m in enumerate(msgs):
                c = m.get("content") if isinstance(m, dict) else None
                if not isinstance(c, list):
                    continue
                has_img = False
                for p in c:
                    t = p.get("type") if isinstance(p, dict) else None
                    _media_check(t, f"messages[{i}]")
                    has_img = has_img or t in IMAGE_TYPES
                if has_img:
                    parts_of[i] = c
        if not parts_of:
            return shared_openai_messages(msgs), None
        why = self.svc.refusal()
        if why:
            raise BadRequest(why, code="images_unavailable")
        if body.get("logprobs"):
            raise BadRequest("logprobs are not supported with images", param="logprobs")
        job = VisionJob(self, "openai")
        stripped = [dict(m, content="") if i in parts_of else m for i, m in enumerate(msgs)]
        out = shared_openai_messages(stripped)  # validates roles, tool_calls, ...; image messages are re-filled below
        for i, c in parts_of.items():
            where = f"messages[{i}]"
            parts = []
            for j, p in enumerate(c):
                if isinstance(p, str):
                    parts.append({"type": "text", "text": p})
                    continue
                if not isinstance(p, dict):
                    raise BadRequest(f"{where}: content part must be an object")
                t = p.get("type")
                if t in ("text", "input_text"):
                    if not isinstance(p.get("text", ""), str):
                        raise BadRequest(f"{where}: text must be a string")
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif t == "image_url":
                    iu = p.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else iu
                    if not isinstance(url, str) or not url:
                        raise BadRequest(f"{where}.content[{j}]: image_url must be an object with a string url", param="messages")
                    parts.append({"type": "image", "_img": job.add("data", url, f"{where}.content[{j}]")})
                else:
                    raise BadRequest(f"{where}: unsupported content part type {t!r}")
            out[i]["content"] = parts
        return out, job

    # ---- Anthropic messages
    def anthropic_messages(self, body, count_only=False):
        msgs = body.get("messages")
        sysb = body.get("system")
        if isinstance(sysb, list):
            for b in sysb:
                if isinstance(b, dict):
                    _media_check(b.get("type"), "system")
                    if b.get("type") in IMAGE_TYPES:
                        raise BadRequest("system: image blocks are not supported in the system prompt", code="unsupported_media")
        if not isinstance(msgs, list):
            return shared_anthropic_messages(body) + (None,)
        nonce = secrets.token_hex(8)
        job = None
        new_msgs = []
        for i, m in enumerate(msgs):
            c = m.get("content") if isinstance(m, dict) else None
            if not isinstance(c, list):
                new_msgs.append(m)
                continue
            role = m.get("role")
            changed = False
            nb = []
            for b in c:
                t = b.get("type") if isinstance(b, dict) else None
                _media_check(t, f"messages.{i}")
                if t == "image":
                    if role != "user":
                        raise BadRequest(f"messages.{i}: image blocks are only valid in user turns", code="unsupported_media")
                    job = job or self._job(count_only)
                    nb.append(self._sentinel(b, i, nonce, job))
                    changed = True
                elif t == "tool_result" and isinstance(b.get("content"), list):
                    inner = []
                    ch = False
                    for x in b["content"]:
                        xt = x.get("type") if isinstance(x, dict) else None
                        _media_check(xt, f"messages.{i}")
                        if xt == "image":
                            job = job or self._job(count_only)
                            inner.append(self._sentinel(x, i, nonce, job))
                            ch = True
                        else:
                            inner.append(x)
                    if ch:
                        nb.append(dict(b, content=inner))
                        changed = True
                    else:
                        nb.append(b)
                else:
                    nb.append(b)
            new_msgs.append(dict(m, content=nb) if changed else m)
        if job is None:
            return shared_anthropic_messages(body) + (None,)
        why = self.svc.refusal()
        if why:
            raise BadRequest(why, code="images_unavailable")
        out, prefill = shared_anthropic_messages(dict(body, messages=new_msgs))
        pat = re.compile(re.escape(f"\x00dgxi-img-{nonce}-") + r"(\d+)\x00")
        for m in out:
            c = m.get("content")
            if isinstance(c, str) and f"\x00dgxi-img-{nonce}-" in c:  # review 4 (L9): this request's sentinel, not any text with the prefix
                m["content"] = _split(c, pat, "\n\n" if m["role"] == "user" else "\n")
        if prefill is not None and f"\x00dgxi-img-{nonce}-" in prefill:
            raise BadRequest("an image cannot be part of the assistant prefill")
        return out, prefill, job

    def _job(self, count_only):
        return VisionJob(self, "anthropic", count_only)

    def _sentinel(self, b, i, nonce, job):
        src = b.get("source")
        where = f"messages.{i}"
        if not isinstance(src, dict):
            raise BadRequest(f"{where}: image block needs a source object")
        st = src.get("type")
        if st == "base64":
            if not isinstance(src.get("data"), str) or not isinstance(src.get("media_type", ""), str):
                raise BadRequest(f"{where}: base64 image source needs string media_type and data")
            idx = job.add("base64", src["data"], where)
        elif st == "url":
            if not isinstance(src.get("url"), str):
                raise BadRequest(f"{where}: url image source needs a string url")
            idx = job.add("data", src["url"], where)  # a data: URL is accepted here too; http(s) needs --image-fetch
        else:
            raise BadRequest(f"{where}: image source type {st!r} is not supported (base64 or url)")
        return {"type": "text", "text": f"\x00dgxi-img-{nonce}-{idx}\x00"}

    # ---- OpenAI responses
    def responses_messages(self, body):
        from server.responses_api import responses_messages as shared
        inp = body.get("input")
        if not isinstance(inp, list):
            return shared(body), None
        nonce = secrets.token_hex(8)
        job = None
        new_inp = []
        for i, it in enumerate(inp):
            c = it.get("content") if isinstance(it, dict) else None
            if not isinstance(c, list):
                new_inp.append(it)
                continue
            nb, changed = [], False
            for p in c:
                t = p.get("type") if isinstance(p, dict) else None
                _media_check(t, f"input[{i}]")
                if t in IMAGE_TYPES:
                    if it.get("role") != "user":
                        raise BadRequest(f"input[{i}]: images are only supported in user messages", param="input")
                    if t != "input_image":
                        raise BadRequest(f"input[{i}]: unsupported content part type {t!r} (use input_image)", param="input")
                    iu = p.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else iu
                    if not isinstance(url, str) or not url:
                        raise BadRequest(f"input[{i}]: input_image needs a string image_url (file_id is not supported)", param="input")
                    job = job or VisionJob(self, "openai")
                    idx = job.add("data", url, f"input[{i}]")
                    nb.append({"type": "input_text", "text": f"\x00dgxi-img-{nonce}-{idx}\x00"})
                    changed = True
                else:
                    nb.append(p)
            new_inp.append(dict(it, content=nb) if changed else it)
        if job is None:
            return shared(body), None
        why = self.svc.refusal()
        if why:
            raise BadRequest(why, code="images_unavailable")
        out = shared(dict(body, input=new_inp))
        pat = re.compile(re.escape(f"\x00dgxi-img-{nonce}-") + r"(\d+)\x00")
        for m in out:
            c = m.get("content")
            if isinstance(c, str) and f"\x00dgxi-img-{nonce}-" in c:  # review 4 (L9): this request's sentinel, not any text with the prefix
                m["content"] = _split(c, pat, "")
        return out, job


def _split(text, pat, joiner):
    """A message string with image sentinels -> content parts [{"type": "text"} | {"type": "image", "_img": i}]. The sentinels were joined with their
    neighbours by `joiner` (the shared converter's join), exactly once per boundary; that one joiner is taken off each side again."""
    pieces = pat.split(text)  # [t0, i0, t1, i1, ..., tn]
    texts, idxs = pieces[0::2], pieces[1::2]
    n = len(idxs)
    parts = []
    jl = len(joiner)
    for k, t in enumerate(texts):
        if joiner:
            if 0 < k < n and t == joiner:
                t = ""  # two sentinels next to each other: one joiner between them
            else:
                if k > 0 and t.startswith(joiner):
                    t = t[jl:]
                if k < n and t.endswith(joiner):
                    t = t[:-jl]
        if t:
            parts.append({"type": "text", "text": t})
        if k < n:
            parts.append({"type": "image", "_img": int(idxs[k])})
    return parts
