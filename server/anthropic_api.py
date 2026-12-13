"""Anthropic-compatible routes: /v1/messages, /v1/messages/count_tokens."""
import asyncio
import contextlib
import json
import logging
import secrets
import time

from starlette.responses import JSONResponse

from server.convert import (BadRequest, ServerBusy, anthropic_messages, anthropic_tool_spec, build_prompt, check_max_tokens, check_prompt, max_new_of,
                            resolve_sampling, run_cpu, stop_ids_of, stop_strings_of, thinking_kwargs)
from server.engine import SESS_DONE, NotReady, Overloaded
from server.gen import Gen, GenStreamingResponse, coalesce, debug_wanted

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
    if isinstance(ex, ServerBusy):  # admission refused (qwen4_moe)
        return ant_error(529, str(ex), "overloaded_error")
    return ant_error(ex.status, str(ex), "request_too_large" if ex.status == 413 else "invalid_request_error")


async def _prompt(cfg, tmpl, body, tspec=None, host=None, count=False):
    """-> (text, ids, start_reasoning). tspec: the ToolSpec (tools rendered, forced prefix); None renders no tools.
    count: token counting only (qwen4_moe: images are decoded and sized, but their pixels are not computed)."""
    vis = getattr(host, "vision", None)  # qwen4_moe image input (server/vision_api_q4m.py); a host without it has none
    job = None
    if vis is None:
        messages, prefill = anthropic_messages(body)
    else:
        messages, prefill, job = vis.anthropic_messages(body, count_only=count)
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
        return await run_cpu(host, build_prompt if job is None else job.build_prompt, tmpl, messages, prefill=prefill, tools=tools, suffix=suffix, **kw)
    except BadRequest:  # admission refused (qwen4_moe ServerBusy) or a q4m image error (its own 400): not a template error
        raise
    except ValueError as ex:
        raise BadRequest(f"chat template: {ex}")


async def count_tokens(request):
    app = request.app.state
    # review 3 (review-2 L7), qwen4_moe: counting needs no engine; a full generation queue must not refuse it (Claude Code counts while its own requests are queued).
    # Only the tokenisation semaphore still applies. Hosts without `admission`: nothing changes.
    adm = getattr(app.host, "admission", None)
    try:
        with (adm.exempt() if adm is not None else contextlib.nullcontext()):
            body = await _body(request)
            _, ids, _ = await _prompt(app.cfg, app.template, body, anthropic_tool_spec(body), app.host, count=True)
    except BadRequest as ex:
        return _err(ex)
    return JSONResponse({"input_tokens": len(ids)})


async def messages(request):
    app = request.app.state
    cfg, tmpl = app.cfg, app.template
    try:
        body = await _body(request)
        tspec = anthropic_tool_spec(body)
        if body.get("stream") is not None and not isinstance(body["stream"], bool):  # review 4 (L10)
            raise BadRequest("stream must be a boolean")
        # review 4 (M4): the cheap validation runs before the expensive prompt build
        if body.get("max_tokens") is None:  # D6: an explicit null is not "unbounded"
            raise BadRequest("max_tokens: field required")
        check_max_tokens(body["max_tokens"])
        samp_body = {k: body[k] for k in ("temperature", "top_p", "top_k") if k in body}
        sampling, _ = resolve_sampling(cfg, samp_body)
        stops = stop_strings_of(body.get("stop_sequences"), "stop_sequences")
        stop_ids = stop_ids_of(cfg, [])
        _, ids, start_reasoning = await _prompt(cfg, tmpl, body, tspec, app.host)
        P = len(ids)
        if P >= cfg.max_seq and body.get("tools"):
            log.info("messages with %d tools: prompt %d tokens >= max_seq %d (model %s)", len(body["tools"]), P,
                     cfg.max_seq, body.get("model"))
        check_prompt(cfg, P, api="anthropic")
        max_new = max_new_of(cfg, P, body["max_tokens"])
    except BadRequest as ex:
        return _err(ex)
    debug = debug_wanted(request)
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
    model = body["model"] if isinstance(body.get("model"), str) and body["model"] else cfg.served_name  # review 4 (L10): only a string is echoed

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

    # review fixes (M3), qwen4_moe (host.usage_at_start): the cache split of the prompt is known only once the prefill has run. message_start is held
    # until the first engine event (SSE comment lines keep the connection alive meanwhile) and carries the final split, input_tokens +
    # cache_read_input_tokens == prompt tokens, the same numbers as message_delta. Hosts without it: message_start at once.
    hold = bool(getattr(app.host, "usage_at_start", False))

    async def stream():
        src = g.events()
        pending = []
        cached0 = 0
        if hold:
            t_wait = time.monotonic()
            async for ev0 in src:
                if ev0:  # review 3 (q10 M8): empty poll ticks are not kept (one per 100 ms during a long prefill)
                    pending.append(ev0)
                if ev0 or g.state == SESS_DONE or g.pipe.token_ids:
                    break
                if time.monotonic() - t_wait > PING_S:
                    yield ": ping\n\n"  # an SSE comment: ignored by every client, not an event
                    t_wait = time.monotonic()
            try:  # review 3 (q10 M8): a released / failed session must not turn into an exception before message_start
                cached0 = int(g.sess.stats().get("cached_tokens", 0) or 0)
            except Exception:  # noqa: BLE001
                cached0 = 0
        yield _ev("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": g.P - cached0, "output_tokens": 0, "cache_read_input_tokens": cached0,
                                             "cache_creation_input_tokens": 0}}})
        yield _ev("ping", {"type": "ping"})

        async def evs():
            for e0 in pending:
                yield e0
            async for e1 in src:
                yield e1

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

        async for ev in (evs() if hold else src):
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
        if hold:
            md["usage"]["cache_creation_input_tokens"] = 0
        if debug:
            md["dgxi"] = g.debug_info()
        yield _ev("message_delta", md)
        yield _ev("message_stop", {"type": "message_stop"})

    return GenStreamingResponse(stream(), g, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
