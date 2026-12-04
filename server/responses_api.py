"""7.4 /v1/responses: the plain-text subset.

Supported: `input` as a string or a list of message items (roles user / assistant / system / developer, content a string or
input_text / output_text parts), `instructions`, `max_output_tokens`, temperature / top_p, `reasoning.effort`, `stream`.
Output: an optional `reasoning` item (content `reasoning_text`), then one assistant `message` with one `output_text`.
Not supported (400): tools, `previous_response_id` / `conversation` (no server-side state), non-text inputs and formats."""
import asyncio
import json
import secrets
import time

from starlette.responses import JSONResponse

from server.convert import (BadRequest, ServerBusy, build_prompt, check_max_tokens, check_prompt, max_new_of, resolve_sampling, run_cpu, stop_ids_of,
                            template_kwargs, thinking_kwargs)
from server.engine import NotReady, Overloaded
from server.gen import Gen, GenStreamingResponse
from server.openai_api import PING_S, _json_body, oai_error


def _content_text(c, where):
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        raise BadRequest(f"{where}: content must be a string or a list of parts")
    out = []
    for p in c:
        t = p.get("type") if isinstance(p, dict) else None
        if t in ("input_text", "output_text", "text"):
            if not isinstance(p.get("text", ""), str):
                raise BadRequest(f"{where}: text must be a string")
            out.append(p.get("text", ""))
        elif t == "refusal":
            if not isinstance(p.get("refusal", ""), str):
                raise BadRequest(f"{where}: refusal must be a string")
            out.append(p.get("refusal", ""))
        else:
            raise BadRequest(f"{where}: unsupported content part type {t!r} (text only)")
    return "".join(out)


def responses_messages(body):
    msgs = []
    if body.get("instructions"):
        if not isinstance(body["instructions"], str):
            raise BadRequest("instructions must be a string", param="instructions")
        msgs.append({"role": "system", "content": body["instructions"]})
    inp = body.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list) and inp:
        for i, it in enumerate(inp):
            if not isinstance(it, dict):
                raise BadRequest(f"input[{i}] must be an object", param="input")
            typ = it.get("type", "message")
            if typ == "reasoning":
                continue  # earlier reasoning items are dropped (the template drops old reasoning too)
            if typ != "message":
                raise BadRequest(f"input[{i}]: item type {typ!r} is not supported (text messages only)", param="input")
            role = it.get("role")
            if role == "developer":
                role = "system"
            if role not in ("user", "assistant", "system"):
                raise BadRequest(f"input[{i}]: unsupported role {role!r}", param="input")
            text = _content_text(it.get("content", ""), f"input[{i}]")
            if role == "system" and msgs and msgs[0]["role"] == "system" and len(msgs) == 1:
                msgs[0]["content"] += "\n\n" + text
            elif role == "system" and msgs:
                raise BadRequest(f"input[{i}]: a system / developer message must come first", param="input")
            else:
                msgs.append({"role": role, "content": text})
    else:
        raise BadRequest("input must be a string or a non-empty list of messages", param="input")
    if not any(m["role"] == "user" for m in msgs):
        raise BadRequest("input needs at least one user message", param="input")
    return msgs


def _check(body):
    if body.get("stream") is not None and not isinstance(body["stream"], bool):  # review 4 (L10)
        raise BadRequest("stream must be a boolean", param="stream")
    for k in ("tools", "previous_response_id", "conversation", "prompt"):
        if body.get(k):
            raise BadRequest(f"{k} is not supported by this server's /v1/responses subset", param=k)
    txt = body["text"] if body.get("text") is not None else {}  # review 4 (L10): [] / 0 / "" are not objects
    if not isinstance(txt, dict) or not isinstance(txt["format"] if txt.get("format") is not None else {}, dict):
        raise BadRequest("text and text.format must be objects", param="text")
    fmt = (txt.get("format") or {}).get("type")
    if fmt not in (None, "text"):
        raise BadRequest("text.format: only {\"type\": \"text\"} is supported", param="text")
    if body.get("tool_choice") not in (None, "none", "auto"):
        raise BadRequest("tool_choice is not supported", param="tool_choice")


async def responses(request):
    app = request.app.state
    cfg, tmpl = app.cfg, app.template
    try:
        body = await _json_body(request)
        _check(body)
        vis = getattr(app.host, "vision", None)  # qwen4_moe image input (server/vision_api_q4m.py); a host without it has none
        job = None
        if vis is None:
            messages = responses_messages(body)
        else:
            messages, job = vis.responses_messages(body)
        kw = thinking_kwargs(cfg.default_thinking)
        reasoning = body["reasoning"] if body.get("reasoning") is not None else {}  # review 4 (L10)
        if not isinstance(reasoning, dict):
            raise BadRequest("reasoning must be an object", param="reasoning")
        effort = reasoning.get("effort")
        ctk = template_kwargs(body.get("chat_template_kwargs"))
        if effort == "none":
            kw["enable_thinking"] = False
        elif effort and tmpl.supports_reasoning_effort:
            if not isinstance(effort, str):
                raise BadRequest("reasoning.effort must be a string", param="reasoning")
            if "enable_thinking" not in ctk:
                kw.pop("enable_thinking", None)  # review 4 (M2): the request's effort replaces the server default
            kw["reasoning_effort"] = effort
        kw.update(ctk)
        check_max_tokens(body.get("max_output_tokens"), "max_output_tokens")  # review 4 (M4): validation before the prompt build
        sampling, _ = resolve_sampling(cfg, {k: body[k] for k in ("temperature", "top_p", "seed") if k in body})
        stop_ids = stop_ids_of(cfg, [])
        try:  # H1/C8: off the event loop
            _, ids, start_reasoning = await run_cpu(app.host, build_prompt if job is None else job.build_prompt, tmpl, messages, **kw)
        except BadRequest:  # admission refused (qwen4_moe ServerBusy) or a q4m image error (its own 400): not a template error
            raise
        except ValueError as ex:
            raise BadRequest(f"chat template: {ex}")
        P = len(ids)
        check_prompt(cfg, P)
        max_new = max_new_of(cfg, P, body.get("max_output_tokens"), "max_output_tokens")
    except BadRequest as ex:
        return oai_error(ex.status, str(ex), code=ex.code, param=ex.param)
    g = Gen(app.host, app.tok, ids, max_new, stop_ids, [], sampling, start_reasoning, api="responses")
    try:
        g.start()
    except (Overloaded, NotReady) as ex:
        return oai_error(503, str(ex), "overloaded_error")
    except RuntimeError as ex:
        return oai_error(400, str(ex))
    rid = "resp_" + secrets.token_hex(24)
    rs_id, msg_id = "rs_" + secrets.token_hex(24), "msg_" + secrets.token_hex(24)
    created = int(time.time())

    def resp_obj(status, output, usage=None):
        r = {"id": rid, "object": "response", "created_at": created, "status": status, "model": cfg.served_name,
             "output": output, "instructions": body.get("instructions"), "max_output_tokens": body.get("max_output_tokens"),
             "temperature": body.get("temperature"), "top_p": body.get("top_p"), "parallel_tool_calls": False,
             "tool_choice": "none", "tools": [], "text": {"format": {"type": "text"}}, "error": None,
             "incomplete_details": None, "metadata": body.get("metadata") or {}, "reasoning": body.get("reasoning"),
             "store": False, "usage": usage}
        if status == "incomplete":
            r["incomplete_details"] = {"reason": "max_output_tokens"}
        return r

    def usage():
        u = g.usage()
        return {"input_tokens": u["prompt_tokens"], "input_tokens_details": {"cached_tokens": u["cached_tokens"]},
                "output_tokens": u["completion_tokens"], "output_tokens_details": {"reasoning_tokens": u["reasoning_tokens"]},
                "total_tokens": u["prompt_tokens"] + u["completion_tokens"]}

    def rs_item(text, status="completed"):
        return {"type": "reasoning", "id": rs_id, "summary": [], "status": status,
                "content": [{"type": "reasoning_text", "text": text}]}

    def msg_item(text, status="completed"):
        return {"type": "message", "id": msg_id, "status": status, "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]}

    def final_status():
        return "incomplete" if g.finish == "length" else "completed"

    if not body.get("stream"):
        reasoning, content, _ = await g.collect(request.is_disconnected)
        if g.finish == "error":
            return oai_error(500, g.error or "engine error", "server_error")
        out = ([rs_item(reasoning)] if reasoning else []) + [msg_item(content, final_status())]
        return JSONResponse(resp_obj(final_status(), out, usage()))

    seq = [0]

    def ev(typ, **kw):
        kw["type"] = typ
        kw["sequence_number"] = seq[0]
        seq[0] += 1
        return f"event: {typ}\ndata: {json.dumps(kw, ensure_ascii=False)}\n\n"

    async def stream():
        yield ev("response.created", response=resp_obj("in_progress", []))
        yield ev("response.in_progress", response=resp_obj("in_progress", []))
        items = []  # finished output items
        cur = None  # "reasoning" | "message"
        buf = []
        last = time.monotonic()

        def open_item(kind):
            idx = len(items)
            if kind == "reasoning":
                yield ev("response.output_item.added", output_index=idx, item=dict(rs_item("", "in_progress"), content=[]))
                yield ev("response.content_part.added", item_id=rs_id, output_index=idx, content_index=0,
                         part={"type": "reasoning_text", "text": ""})
            else:
                yield ev("response.output_item.added", output_index=idx, item=dict(msg_item("", "in_progress"), content=[]))
                yield ev("response.content_part.added", item_id=msg_id, output_index=idx, content_index=0,
                         part={"type": "output_text", "text": "", "annotations": [], "logprobs": []})

        def close_item(kind, status="completed"):
            idx = len(items)
            text = "".join(buf)
            if kind == "reasoning":
                yield ev("response.reasoning_text.done", item_id=rs_id, output_index=idx, content_index=0, text=text)
                yield ev("response.content_part.done", item_id=rs_id, output_index=idx, content_index=0,
                         part={"type": "reasoning_text", "text": text})
                it = rs_item(text)
            else:
                yield ev("response.output_text.done", item_id=msg_id, output_index=idx, content_index=0, text=text,
                         logprobs=[])
                yield ev("response.content_part.done", item_id=msg_id, output_index=idx, content_index=0,
                         part={"type": "output_text", "text": text, "annotations": [], "logprobs": []})
                it = msg_item(text, status)
            yield ev("response.output_item.done", output_index=idx, item=it)
            items.append(it)

        async for evs in g.events():
            emitted = False
            for k, v in evs:
                if k not in ("reasoning", "content") or not v:
                    continue
                kind = "reasoning" if k == "reasoning" else "message"
                if cur != kind:
                    if cur is not None:
                        for x in close_item(cur):
                            yield x
                    cur, buf = kind, []
                    for x in open_item(kind):
                        yield x
                buf.append(v)
                if kind == "reasoning":
                    yield ev("response.reasoning_text.delta", item_id=rs_id, output_index=len(items), content_index=0, delta=v)
                else:
                    yield ev("response.output_text.delta", item_id=msg_id, output_index=len(items), content_index=0,
                             delta=v, logprobs=[])
                emitted = True
            if emitted:
                last = time.monotonic()
            elif time.monotonic() - last > PING_S:
                yield ": ping\n\n"
                last = time.monotonic()
        if g.finish == "error":
            yield ev("error", code="server_error", message=g.error or "engine error", param=None)
            yield ev("response.failed", response=dict(resp_obj("failed", items, usage()),
                                                      error={"code": "server_error", "message": g.error or "engine error"}))
            return
        if cur is not None and cur != "message":
            for x in close_item(cur):
                yield x
            cur = None
        if cur is None:
            cur, buf = "message", []
            for x in open_item("message"):
                yield x
        for x in close_item("message", final_status()):
            yield x
        st = final_status()
        yield ev("response.completed" if st == "completed" else "response.incomplete", response=resp_obj(st, items, usage()))

    return GenStreamingResponse(stream(), g, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
