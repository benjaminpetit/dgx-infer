"""OpenAI-compatible routes: /v1/chat/completions, /v1/completions, /v1/models."""
import asyncio
import json
import os
import secrets
import time
import uuid

from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse

from server.convert import (BadRequest, PayloadTooLarge, RequestTimeout, build_prompt, check_max_tokens, check_prompt, max_new_of, openai_messages,
                            openai_tool_spec, resolve_sampling, run_cpu, ServerBusy, stop_ids_of, stop_strings_of, template_kwargs,
                            thinking_kwargs)
from server.engine import NotReady, Overloaded
from server.gen import Gen, GenStreamingResponse, coalesce, debug_wanted

PING_S = 10.0  # SSE comment keep-alive while queued or prefilling (a cold 128K prefill takes about 45 s); <= 15 s apart


def oai_error(status, msg, typ="invalid_request_error", code=None, param=None):
    if status == 503 and typ == "invalid_request_error":  # admission refused (qwen4_moe, engine_q4m.ServerBusy)
        typ = "overloaded_error"
    return JSONResponse({"error": {"message": msg, "type": typ, "param": param, "code": code}}, status_code=status)


def _sse(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _usage(g):
    u = g.usage()
    return {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
            "total_tokens": u["prompt_tokens"] + u["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": u["cached_tokens"]},
            "completion_tokens_details": {"reasoning_tokens": u["reasoning_tokens"]}}


def _call_json(c):
    return {"id": "call_" + secrets.token_hex(12), "type": "function",
            "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}


def check_stream(body):
    """review 4 (L10): "stream": "false" was truthy and switched streaming on."""
    if body.get("stream") is not None and not isinstance(body["stream"], bool):
        raise BadRequest("stream must be a boolean", param="stream")


def _common_checks(body):
    check_stream(body)
    n = body.get("n", 1)
    if n is not None and (isinstance(n, bool) or n != 1):  # review 4 (L10): True == 1
        raise BadRequest("only n = 1 is supported", param="n")
    rf = body.get("response_format")
    if rf is not None and not isinstance(rf, dict):  # review 4 (L10): [] / 0 / "" are not objects either
        raise BadRequest("response_format must be an object", param="response_format")
    if rf and rf.get("type") not in (None, "text"):
        raise BadRequest("response_format: only {\"type\": \"text\"} is supported", param="response_format")


def _int_in(v, lo, hi, name):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise BadRequest(f"{name} must be an integer in [{lo}, {hi}]", param=name)
    return v


def chat_logprobs_of(body):
    """7.4: None (off) or the number of alternatives per token (chat: logprobs bool + top_logprobs 0..20)."""
    lp = body.get("logprobs")
    if lp not in (None, True, False):
        raise BadRequest("logprobs must be a boolean", param="logprobs")
    top = _int_in(body.get("top_logprobs"), 0, 20, "top_logprobs")
    if top and not lp:
        raise BadRequest("top_logprobs requires logprobs: true", param="top_logprobs")
    return (top or 0) if lp else None


def _completion_lp(g, a, b, off):
    """Legacy completions logprobs object of counted tokens [a, b); text offsets start at `off`."""
    ent = g.lp_entries(a, b)
    out = {"tokens": [], "token_logprobs": [], "top_logprobs": [] if g.logprobs else None, "text_offset": []}
    for e in ent:
        out["tokens"].append(e["token"])
        out["token_logprobs"].append(e["logprob"])
        out["text_offset"].append(off)
        off += len(e["token"])
        if g.logprobs:
            out["top_logprobs"].append({t["token"]: t["logprob"] for t in e["top_logprobs"]})
    return out, off


def include_usage_of(body):
    """H1/C9: validated before g.start(), so a malformed stream_options cannot leak a started session."""
    so = body.get("stream_options")
    if so is None:
        return False
    if not isinstance(so, dict):
        raise BadRequest("stream_options must be an object", param="stream_options")
    return bool(so.get("include_usage"))


def _admission_exempt():
    from server.engine_q4m import _EXEMPT
    return _EXEMPT.get()


def _body_idle_s():
    try:
        return float(os.environ.get("DGXI_BODY_IDLE_S", "30"))
    except ValueError:
        return 30.0


async def read_json_body(request):
    """The request body as a JSON object. H1/C8: capped at cfg.max_body_bytes (413), checked on Content-Length and on the
    bytes actually received (chunked bodies), before anything is parsed."""
    adm = getattr(request.app.state.host, "admission", None)
    if adm is not None:  # qwen4_moe: a full queue refuses before the body is read and parsed (review fixes, M2)
        adm.check()
        rctr = "xreading" if _admission_exempt() else "reading"  # review 4 (H19): count_tokens bodies are counted apart
        setattr(adm, rctr, getattr(adm, rctr) + 1)  # review 3 (q10 M7): a body being received counts against the queue (N clients could buffer N x max-body-mib unseen)
    try:
        limit = getattr(request.app.state.cfg, "max_body_bytes", 0)
        cl = request.headers.get("content-length")
        if limit and cl and cl.isascii() and cl.isdigit() and len(cl) <= 20 and int(cl) > limit:  # review 4 (M5): int('²') raises ValueError
            raise PayloadTooLarge(f"the request body is larger than the {limit} byte limit", code="request_too_large")
        chunks, n = [], 0
        try:
            it = request.stream().__aiter__()
            idle = _body_idle_s() if adm is not None else 0.0
            while True:
                try:  # review 4 (H19): a stalled upload held a `reading` slot for ever; qwen4_moe: no chunk for DGXI_BODY_IDLE_S seconds ends it
                    c = await (asyncio.wait_for(it.__anext__(), idle) if idle > 0 else it.__anext__())
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    raise RequestTimeout("the request body was not received in time", code="request_timeout")
                n += len(c)
                if limit and n > limit:
                    raise PayloadTooLarge(f"the request body is larger than the {limit} byte limit", code="request_too_large")
                chunks.append(c)
        except ClientDisconnect:  # the client went away mid-upload: nobody reads the answer, but it must not be a 500
            raise BadRequest("client disconnected")
        raw = b"".join(chunks)
        del chunks
        try:
            if adm is not None and len(raw) > (1 << 20):  # qwen4_moe: parsing up to 64 MiB of JSON must not stall /health and the SSE pings of other requests
                body = await asyncio.to_thread(json.loads, raw)
            else:
                body = json.loads(raw)
        except Exception:  # noqa: BLE001
            raise BadRequest("the request body is not valid JSON")
    finally:
        if adm is not None:
            setattr(adm, rctr, getattr(adm, rctr) - 1)
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    return body


_json_body = read_json_body


def _start(g):
    try:
        g.start()
    except Overloaded as ex:
        return oai_error(503, str(ex), "overloaded_error")
    except NotReady as ex:
        return oai_error(503, str(ex), "overloaded_error")
    except RuntimeError as ex:
        return oai_error(400, str(ex))
    return None


async def chat_completions(request):
    app = request.app.state
    cfg, tmpl = app.cfg, app.template
    try:
        body = await _json_body(request)
        _common_checks(body)
        tspec = openai_tool_spec(body)
        vis = getattr(app.host, "vision", None)  # qwen4_moe image input (server/vision_api_q4m.py); a host without it has none
        job = None
        if vis is None:
            messages = openai_messages(body.get("messages"))
        else:
            messages, job = vis.openai_messages(body)
        kw = thinking_kwargs(cfg.default_thinking)
        ctk = template_kwargs(body.get("chat_template_kwargs"))
        effort = body.get("reasoning_effort")
        if effort and tmpl.supports_reasoning_effort:
            if not isinstance(effort, str):
                raise BadRequest("reasoning_effort must be a string", param="reasoning_effort")
            if "enable_thinking" not in ctk:
                kw.pop("enable_thinking", None)  # review 4 (M2): the request's effort replaces the server default; both together are a template conflict
        kw.update(ctk)
        if effort and tmpl.supports_reasoning_effort:
            kw.setdefault("reasoning_effort", effort)
        if tspec.forced_prefix:
            kw["enable_thinking"] = False
            kw.pop("reasoning_effort", None)  # review 4 (M2): thinking is forced off; an effort would conflict with it
        # review 4 (M4): the cheap validation runs before the expensive prompt build (tokenisation, image fetch and decode)
        max_tokens, max_param = body.get("max_completion_tokens"), "max_completion_tokens"
        if max_tokens is None:  # D6: an explicit null max_completion_tokens does not shadow max_tokens
            max_tokens, max_param = body.get("max_tokens"), "max_tokens"
        check_max_tokens(max_tokens, max_param)
        sampling, _ = resolve_sampling(cfg, body)
        stops = stop_strings_of(body.get("stop"))
        stop_ids = stop_ids_of(cfg, body.get("stop_token_ids"))
        nlp = chat_logprobs_of(body)
        include_usage = include_usage_of(body)
        try:  # H1/C8: Jinja2 + tokenization of a 100K+ token prompt must not stall the event loop (SSE, pings, /health)
            _, ids, start_reasoning = await run_cpu(app.host, build_prompt if job is None else job.build_prompt, tmpl, messages,
                                                    tools=tspec.tools, suffix=tspec.forced_prefix, **kw)
        except BadRequest:  # admission refused (qwen4_moe ServerBusy) or a q4m image error (its own 400): not a template error
            raise
        except ValueError as ex:
            raise BadRequest(f"chat template: {ex}")
        P = len(ids)
        check_prompt(cfg, P)
        max_new = max_new_of(cfg, P, max_tokens, max_param)
    except BadRequest as ex:
        return oai_error(ex.status, str(ex), code=ex.code, param=ex.param)
    include_reasoning = body.get("include_reasoning", True) is not False
    debug = debug_wanted(request)
    g = Gen(app.host, app.tok, ids, max_new, stop_ids, stops, sampling, start_reasoning, api="chat", debug=debug,
            tools=tspec, logprobs=nlp)
    err = _start(g)
    if err is not None:
        return err
    cid = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())
    model = cfg.served_name

    if not body.get("stream"):
        reasoning, content, calls = await g.collect(request.is_disconnected)
        if g.finish == "error":
            return oai_error(500, g.error or "engine error", "server_error")
        msg = {"role": "assistant", "content": content or (None if calls else ""),
               "reasoning_content": (reasoning or None) if include_reasoning else None}
        if calls:
            msg["tool_calls"] = [_call_json(c) for c in calls]
        lpo = None if nlp is None else {"content": g.lp_entries(0, g.pipe.completion_tokens), "refusal": None}
        out = {"id": cid, "object": "chat.completion", "created": created, "model": model,
               "choices": [{"index": 0, "message": msg, "logprobs": lpo, "finish_reason": g.finish}], "usage": _usage(g)}
        if debug:
            out["dgxi"] = g.debug_info()
        return JSONResponse(out)

    def chunk(delta, finish=None, lp=None):
        return _sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                     "choices": [{"index": 0, "delta": delta,
                                  "logprobs": None if lp is None else {"content": lp, "refusal": None},
                                  "finish_reason": finish}]})

    async def stream():
        yield chunk({"role": "assistant", "content": ""})
        last = time.monotonic()
        ncalls = 0
        lp_sent = 0
        async for ev in g.events():
            lp = None
            emitted = False
            if nlp is not None and g.pipe.completion_tokens > lp_sent:  # this batch's tokens ride on its first chunk
                lp = g.lp_entries(lp_sent, g.pipe.completion_tokens)
                lp_sent += len(lp)
            for k, v in coalesce(ev):
                if k == "reasoning" and include_reasoning:
                    yield chunk({"reasoning_content": v}, lp=lp)
                elif k == "content":
                    yield chunk({"content": v}, lp=lp)
                elif k == "tool_call":
                    yield chunk({"tool_calls": [dict(index=ncalls, **_call_json(v))]}, lp=lp)
                    ncalls += 1
                else:
                    continue
                lp = None
                emitted = True
            if lp:
                yield chunk({}, lp=lp)
                emitted = True
            if emitted:
                last = time.monotonic()
            elif time.monotonic() - last > PING_S:  # D6: also while reasoning is hidden (include_reasoning: false)
                yield ": ping\n\n"
                last = time.monotonic()
        if g.finish == "error":
            yield _sse({"error": {"message": g.error or "engine error", "type": "server_error", "code": 500}})
            yield "data: [DONE]\n\n"
            return
        yield chunk({}, g.finish)
        if include_usage or debug:
            u = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [],
                 "usage": _usage(g)}
            if debug:
                u["dgxi"] = g.debug_info()
            yield _sse(u)
        yield "data: [DONE]\n\n"

    return GenStreamingResponse(stream(), g, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def completions(request):
    app = request.app.state
    cfg, tok = app.cfg, app.tok
    try:
        body = await _json_body(request)
        _common_checks(body)
        for k in ("echo", "suffix"):
            if body.get(k):
                raise BadRequest(f"{k} is not supported", param=k)
        bo = body.get("best_of", 1)
        if bo is not None and (isinstance(bo, bool) or bo != 1):
            raise BadRequest("best_of > 1 is not supported", param="best_of")
        check_max_tokens(body.get("max_tokens", 16))  # review 4 (M4): validation before the tokenisation
        sampling, _ = resolve_sampling(cfg, body)
        stops = stop_strings_of(body.get("stop"))
        stop_ids = stop_ids_of(cfg, body.get("stop_token_ids"))
        nlp = _int_in(body.get("logprobs"), 0, 20, "logprobs")
        include_usage = include_usage_of(body)
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]
        if isinstance(prompt, str):
            ids = await run_cpu(app.host, tok.encode, prompt)
        elif isinstance(prompt, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in prompt):
            # H1/B1: a token id outside the vocabulary is an out-of-range embedding-table read on the GPU
            vocab = tok.tk.get_vocab_size()
            if any(not 0 <= x < vocab for x in prompt):
                raise BadRequest(f"prompt token ids must be integers in [0, {vocab - 1}]", param="prompt")
            ids = list(prompt)
        else:
            raise BadRequest("prompt must be a string or a list of token ids", param="prompt")
        P = len(ids)
        check_prompt(cfg, P)
        max_new = max_new_of(cfg, P, body.get("max_tokens", 16))
    except BadRequest as ex:
        return oai_error(ex.status, str(ex), code=ex.code, param=ex.param)
    debug = debug_wanted(request)
    g = Gen(app.host, tok, ids, max_new, stop_ids, stops, sampling, None, api="completions", debug=debug, logprobs=nlp)
    err = _start(g)
    if err is not None:
        return err
    cid = "cmpl-" + uuid.uuid4().hex
    created = int(time.time())
    model = cfg.served_name
    if not body.get("stream"):
        _, content, _ = await g.collect(request.is_disconnected)
        if g.finish == "error":
            return oai_error(500, g.error or "engine error", "server_error")
        lpo = None if nlp is None else _completion_lp(g, 0, g.pipe.completion_tokens, 0)[0]
        out = {"id": cid, "object": "text_completion", "created": created, "model": model,
               "choices": [{"index": 0, "text": content, "logprobs": lpo, "finish_reason": g.finish}], "usage": _usage(g)}
        if debug:
            out["dgxi"] = g.debug_info()
        return JSONResponse(out)

    def chunk(text, finish=None, lp=None):
        return _sse({"id": cid, "object": "text_completion", "created": created, "model": model,
                     "choices": [{"index": 0, "text": text, "logprobs": lp, "finish_reason": finish}]})

    async def stream():
        lp_sent, off = 0, 0
        yield ": ping\n\n"  # headers and a first byte at once, as chat's role chunk does
        last = time.monotonic()
        async for ev in g.events():
            c = "".join(v for k, v in ev if k in ("content", "reasoning"))
            lp = None
            if nlp is not None and g.pipe.completion_tokens > lp_sent:
                lp, off = _completion_lp(g, lp_sent, g.pipe.completion_tokens, off)
                lp_sent += len(lp["tokens"])
            if c or lp:
                yield chunk(c, lp=lp)
                last = time.monotonic()
            elif time.monotonic() - last > PING_S:
                yield ": ping\n\n"
                last = time.monotonic()
        if g.finish == "error":
            yield _sse({"error": {"message": g.error or "engine error", "type": "server_error", "code": 500}})
            yield "data: [DONE]\n\n"
            return
        yield chunk("", g.finish)
        if include_usage or debug:
            u = {"id": cid, "object": "text_completion", "created": created, "model": model, "choices": [], "usage": _usage(g)}
            if debug:
                u["dgxi"] = g.debug_info()
            yield _sse(u)
        yield "data: [DONE]\n\n"

    return GenStreamingResponse(stream(), g, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def models(request):
    app = request.app.state
    return JSONResponse({"object": "list", "data": [{"id": app.cfg.served_name, "object": "model", "created": app.t0,
                                                      "owned_by": "dgxi", "max_model_len": app.cfg.max_seq}]})
