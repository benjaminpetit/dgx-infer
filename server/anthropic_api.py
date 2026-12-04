"""Anthropic-compatible routes: /v1/messages, /v1/messages/count_tokens."""
import asyncio
import json
import logging
import secrets
import time

from starlette.responses import JSONResponse

from server.convert import (BadRequest, anthropic_messages, anthropic_tool_spec, build_prompt, check_prompt, max_new_of,
                            resolve_sampling, stop_ids_of, stop_strings_of, thinking_kwargs)
from server.engine import NotReady, Overloaded
from server.gen import Gen, GenStreamingResponse, coalesce

log = logging.getLogger("dgxi")
PING_S = 10.0  # keep-alive while the engine is queued or prefilling (a cold 128K prefill takes about 45 s); <= 15 s apart
STOP_REASON = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


def ant_error(status, msg, typ="invalid_request_error"):
    return JSONResponse({"type": "error", "error": {"type": typ, "message": msg}}, status_code=status)


def _ev(name, obj):
    return f"event: {name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n"


async def _body(request):
    from server.openai_api import read_json_body  # H1/C8: the size cap lives with the shared reader
    return await read_json_body(request)


def _err(ex):
    """BadRequest -> Anthropic error response (413 is request_too_large)."""
    return ant_error(ex.status, str(ex), "request_too_large" if ex.status == 413 else "invalid_request_error")


async def _prompt(cfg, tmpl, body, tspec=None):
    """-> (text, ids, start_reasoning). tspec: the ToolSpec (tools rendered, forced prefix); None renders no tools."""
    messages, prefill = anthropic_messages(body)
    th = body.get("thinking")
    if isinstance(th, dict) and th.get("type") in ("enabled", "adaptive"):
        kw = {"enable_thinking": True}
    elif isinstance(th, dict) and th.get("type") == "disabled":
        kw = {"enable_thinking": False}
    else:
        kw = thinking_kwargs(cfg.anthropic_default_thinking)
    tools, suffix = (tspec.tools, tspec.forced_prefix) if tspec is not None else (None, "")
    if suffix:
        kw["enable_thinking"] = False  # forced tool use turns thinking off (the Anthropic API rejects the combination)
    try:  # H1/C8: off the event loop (Jinja2 + tokenization of a long prompt)
        return await asyncio.to_thread(build_prompt, tmpl, messages, prefill=prefill, tools=tools, suffix=suffix, **kw)
    except ValueError as ex:
        raise BadRequest(f"chat template: {ex}")


async def count_tokens(request):
    app = request.app.state
    try:
        body = await _body(request)
        _, ids, _ = await _prompt(app.cfg, app.template, body, anthropic_tool_spec(body))
    except BadRequest as ex:
        return _err(ex)
    return JSONResponse({"input_tokens": len(ids)})


async def messages(request):
    app = request.app.state
    cfg, tmpl = app.cfg, app.template
    try:
        body = await _body(request)
        tspec = anthropic_tool_spec(body)
        _, ids, start_reasoning = await _prompt(cfg, tmpl, body, tspec)
        P = len(ids)
        if P >= cfg.max_seq and body.get("tools"):
            log.info("messages with %d tools: prompt %d tokens >= max_seq %d (model %s)", len(body["tools"]), P,
                     cfg.max_seq, body.get("model"))
        check_prompt(cfg, P, api="anthropic")
        if body.get("max_tokens") is None:  # D6: an explicit null is not "unbounded"
            raise BadRequest("max_tokens: field required")
        max_new = max_new_of(cfg, P, body["max_tokens"])
        samp_body = {k: body[k] for k in ("temperature", "top_p", "top_k") if k in body}
        sampling, _ = resolve_sampling(cfg, samp_body)
        stops = stop_strings_of(body.get("stop_sequences"), "stop_sequences")
        stop_ids = stop_ids_of(cfg, [])
    except BadRequest as ex:
        return _err(ex)
    debug = request.headers.get("x-dgxi-debug") == "1"
    g = Gen(app.host, app.tok, ids, max_new, stop_ids, stops, sampling, start_reasoning, api="messages", debug=debug,
            tools=tspec)
    try:
        g.start()
    except Overloaded as ex:
        return ant_error(529, str(ex), "overloaded_error")
    except NotReady as ex:
        return ant_error(529, str(ex), "overloaded_error")
    except RuntimeError as ex:
        return ant_error(400, str(ex))
    mid = "msg_" + secrets.token_hex(12)
    model = body.get("model") or cfg.served_name

    def stop_fields():
        if g.pipe.stopped is not None and not g.pipe.tool_calls:
            return "stop_sequence", g.pipe.stopped
        return STOP_REASON.get(g.finish, "end_turn"), None

    if not body.get("stream"):
        reasoning, content, calls = await g.collect(request.is_disconnected)
        if g.finish == "error":
            return ant_error(500, g.error or "engine error", "api_error")
        blocks = []
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning, "signature": "dgxi"})
        if content or not blocks and not calls:
            blocks.append({"type": "text", "text": content})
        for c in calls:
            blocks.append({"type": "tool_use", "id": "toolu_" + secrets.token_hex(12), "name": c.name, "input": c.args})
        sr, ss = stop_fields()
        u = g.usage()
        out = {"id": mid, "type": "message", "role": "assistant", "model": model, "content": blocks, "stop_reason": sr,
               "stop_sequence": ss, "usage": {"input_tokens": u["prompt_tokens"] - u["cached_tokens"],  # Anthropic: excludes cache reads
                                              "output_tokens": u["completion_tokens"],
                                              "cache_read_input_tokens": u["cached_tokens"], "cache_creation_input_tokens": 0}}
        if debug:
            out["dgxi"] = g.debug_info()
        return JSONResponse(out)

    async def stream():
        yield _ev("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": g.P, "output_tokens": 0, "cache_read_input_tokens": 0,
                                             "cache_creation_input_tokens": 0}}})
        yield _ev("ping", {"type": "ping"})
        idx = -1
        cur = None  # "thinking" | "text"
        last = time.monotonic()

        def close():
            out = []
            if cur == "thinking":
                out.append(_ev("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                       "delta": {"type": "signature_delta", "signature": "dgxi"}}))
            if cur is not None:
                out.append(_ev("content_block_stop", {"type": "content_block_stop", "index": idx}))
            return out

        async for ev in g.events():
            emitted = False
            for k, v in coalesce(ev):  # one delta per poll batch and block type
                if k == "tool_call":
                    for x in close():
                        yield x
                    idx += 1
                    cur = None
                    yield _ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {
                        "type": "tool_use", "id": "toolu_" + secrets.token_hex(12), "name": v.name, "input": {}}})
                    yield _ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {
                        "type": "input_json_delta", "partial_json": json.dumps(v.args, ensure_ascii=False)}})
                    yield _ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                    emitted = True
                    continue
                if k not in ("reasoning", "content"):
                    continue
                want = "thinking" if k == "reasoning" else "text"
                if cur != want:
                    for x in close():
                        yield x
                    idx += 1
                    cur = want
                    cb = {"type": "thinking", "thinking": "", "signature": ""} if want == "thinking" else {"type": "text", "text": ""}
                    yield _ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": cb})
                delta = {"type": "thinking_delta", "thinking": v} if want == "thinking" else {"type": "text_delta", "text": v}
                yield _ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": delta})
                emitted = True
            if emitted:
                last = time.monotonic()
            elif time.monotonic() - last > PING_S:
                yield _ev("ping", {"type": "ping"})
                last = time.monotonic()
        if g.finish == "error":
            yield _ev("error", {"type": "error", "error": {"type": "api_error", "message": g.error or "engine error"}})
            return
        if idx < 0:  # D8: immediate EOS: one empty text block, as the non-stream response has
            idx = 0
            cur = "text"
            yield _ev("content_block_start", {"type": "content_block_start", "index": 0,
                                              "content_block": {"type": "text", "text": ""}})
        for x in close():
            yield x
        sr, ss = stop_fields()
        md = {"type": "message_delta", "delta": {"stop_reason": sr, "stop_sequence": ss},
              "usage": {"input_tokens": g.P - g.usage()["cached_tokens"],  # the final counts override message_start's
                        "output_tokens": g.pipe.completion_tokens,
                        "cache_read_input_tokens": g.usage()["cached_tokens"]}}  # D8: known only at the end
        if debug:
            md["dgxi"] = g.debug_info()
        yield _ev("message_delta", md)
        yield _ev("message_stop", {"type": "message_stop"})

    return GenStreamingResponse(stream(), g, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
