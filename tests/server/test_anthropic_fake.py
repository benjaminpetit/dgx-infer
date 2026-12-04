MSGS = "/v1/messages"
BODY = {"model": "claude-x", "max_tokens": 100, "messages": [{"role": "user", "content": "Hi"}]}


def test_stream_event_sequence(srv):
    st, ev = srv.sse(MSGS, dict(BODY, stream=True))
    assert st == 200
    names = [n for n, _ in ev]
    assert names[0] == "message_start" and names[1] == "ping" and names[-2:] == ["message_delta", "message_stop"]
    body = [x for x in ev if x[0] not in ("ping",)]
    seq = [(n, d.get("content_block", {}).get("type") or d.get("delta", {}).get("type")) for n, d in body[1:-2]]
    assert seq[0] == ("content_block_start", "thinking") and seq[-1][0] == "content_block_stop"
    assert ("content_block_delta", "signature_delta") in seq and ("content_block_start", "text") in seq
    i_th = [d["index"] for n, d in body if n == "content_block_start"]
    assert i_th == [0, 1]
    th = "".join(d["delta"]["thinking"] for n, d in ev if n == "content_block_delta" and d["delta"]["type"] == "thinking_delta")
    tx = "".join(d["delta"]["text"] for n, d in ev if n == "content_block_delta" and d["delta"]["type"] == "text_delta")
    assert th == "Let me think." and tx == "Hello there!"
    ms = ev[0][1]["message"]
    assert ms["id"].startswith("msg_") and len(ms["id"]) == 28 and ms["model"] == "claude-x" and ms["usage"]["input_tokens"] > 0
    md = ev[-2][1]
    assert md["delta"] == {"stop_reason": "end_turn", "stop_sequence": None}
    assert md["usage"]["output_tokens"] == len(srv.engine.script)


def test_nonstream_and_stop_reasons(srv):
    st, d = srv.post(MSGS, BODY)
    assert st == 200 and d["type"] == "message" and d["stop_reason"] == "end_turn"
    assert d["content"] == [{"type": "thinking", "thinking": "Let me think.", "signature": "dgxi"},
                            {"type": "text", "text": "Hello there!"}]
    st, d = srv.post(MSGS, dict(BODY, max_tokens=2))
    assert d["stop_reason"] == "max_tokens" and d["usage"]["output_tokens"] == 2
    srv.script("think</think>\n\none two END three")
    st, d = srv.post(MSGS, dict(BODY, stop_sequences=["END"]))
    assert d["stop_reason"] == "stop_sequence" and d["stop_sequence"] == "END" and d["content"][-1]["text"] == "one two "


def test_thinking_disabled_and_prefill(srv, template):
    srv.script("Answer only.")
    st, d = srv.post(MSGS, dict(BODY, thinking={"type": "disabled"}))
    assert d["content"] == [{"type": "text", "text": "Answer only."}]
    srv.script(" world.")
    st, d = srv.post(MSGS, dict(BODY, messages=BODY["messages"] + [{"role": "assistant", "content": "Hello"}]))
    assert d["content"] == [{"type": "text", "text": " world."}]


def test_system_blocks_and_count_tokens(srv, template):
    body = dict(BODY, system=[{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}])
    st, d = srv.post(MSGS + "/count_tokens", body)
    want = len(template.prompt_ids([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]))
    assert st == 200 and d == {"input_tokens": want}
    st, d = srv.post(MSGS + "?beta=true", body)
    assert st == 200


def test_errors(srv):
    for b in [dict(BODY, messages=[]), {k: v for k, v in BODY.items() if k != "max_tokens"},
              dict(BODY, messages=[{"role": "user", "content": [{"type": "image", "source": {}}]}]),
              dict(BODY, tools=[{"name": "f", "input_schema": {"type": "object"}}], tool_choice={"type": "tool", "name": "g"})]:
        st, d = srv.post(MSGS, b)
        assert st == 400 and d["type"] == "error" and d["error"]["type"] == "invalid_request_error", b
    srv.cfg.api_key = "k2"
    st, d = srv.post(MSGS, BODY)
    assert st == 401 and d["error"]["type"] == "authentication_error"
    assert srv.post(MSGS, BODY, {"x-api-key": "k2"})[0] == 200


def test_system_role_inside_messages(srv, template):
    # Claude Code puts an extra system message after the user turn; thinking "adaptive" means enabled
    body = dict(BODY, system="Main system.", thinking={"type": "adaptive"},
                messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                          {"role": "system", "content": [{"type": "text", "text": "# Environment"}]}])
    st, d = srv.post(MSGS + "/count_tokens", body)
    want = len(template.prompt_ids([{"role": "system", "content": "Main system."},
                                    {"role": "user", "content": "Hi\n\n# Environment"}], enable_thinking=True))
    assert st == 200 and d["input_tokens"] == want
    st, d = srv.post(MSGS, body)
    assert st == 200 and d["content"][0]["type"] == "thinking"
