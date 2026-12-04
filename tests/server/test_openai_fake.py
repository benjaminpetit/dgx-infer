import json
import socket
import threading
import time

CHAT = "/v1/chat/completions"
MSG = [{"role": "user", "content": "Hi"}]


def test_health_and_models(srv):
    assert srv.get("/health") == (200, {"status": "ok"})
    st, d = srv.get("/v1/models")
    assert st == 200 and d["data"][0]["id"] == "test-model" and d["data"][0]["max_model_len"] == 4096


def test_chat_nonstream(srv):
    st, d = srv.post(CHAT, {"model": "x", "messages": MSG, "temperature": 0})
    assert st == 200, d
    m = d["choices"][0]["message"]
    assert m["content"] == "Hello there!" and m["reasoning_content"] == "Let me think."
    assert d["choices"][0]["finish_reason"] == "stop" and d["model"] == "test-model"
    n = len(srv.engine.script)
    assert d["usage"]["completion_tokens"] == n and d["usage"]["total_tokens"] == d["usage"]["prompt_tokens"] + n
    assert d["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0
    kw = srv.engine.sessions[-1].kwargs
    assert kw["temperature"] == 0.0 and kw["top_k"] == 0 and kw["top_p"] == 1.0


def test_chat_stream_sequence(srv):
    st, ev = srv.sse(CHAT, {"messages": MSG, "stream": True, "stream_options": {"include_usage": True}})
    assert st == 200
    data = [d for _, d in ev]
    assert data[-1] == "[DONE]"
    chunks = data[:-1]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert all(c["object"] == "chat.completion.chunk" and c["id"] == chunks[0]["id"] for c in chunks)
    r = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
    t = "".join(c["choices"][0]["delta"].get("content", "") or "" for c in chunks if c["choices"])
    assert r == "Let me think." and t == "Hello there!"
    fin = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
    assert len(fin) == 1 and fin[0]["choices"][0]["finish_reason"] == "stop" and fin[0]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == len(srv.engine.script)
    kw = srv.engine.sessions[-1].kwargs  # defaults from generation_config.json
    assert kw["temperature"] == 1.0 and kw["top_k"] == 20 and abs(kw["top_p"] - 0.95) < 1e-6 and kw["seed"] > 0


def test_length_and_stop_string(srv):
    st, d = srv.post(CHAT, {"messages": MSG, "max_tokens": 3})
    assert d["choices"][0]["finish_reason"] == "length" and d["usage"]["completion_tokens"] == 3
    srv.script("thinking</think>\n\nalpha beta STOP gamma delta")
    st, d = srv.post(CHAT, {"messages": MSG, "stop": ["STOP"]})
    assert d["choices"][0]["message"]["content"] == "alpha beta " and d["choices"][0]["finish_reason"] == "stop"
    st, ev = srv.sse(CHAT, {"messages": MSG, "stop": "STOP", "stream": True})
    t = "".join(c["choices"][0]["delta"].get("content", "") or "" for _, c in ev[:-1] if c["choices"])
    assert t == "alpha beta "


def test_no_reasoning_and_thinking_off(srv):
    st, d = srv.post(CHAT, {"messages": MSG, "include_reasoning": False})
    assert d["choices"][0]["message"]["reasoning_content"] is None
    srv.script("Plain answer.")
    st, d = srv.post(CHAT, {"messages": MSG, "chat_template_kwargs": {"enable_thinking": False}})
    assert d["choices"][0]["message"] == {"role": "assistant", "content": "Plain answer.", "reasoning_content": None}


def test_debug_ids(srv):
    st, d = srv.post(CHAT, {"messages": MSG}, {"x-dgxi-debug": "1"})
    assert d["dgxi"]["token_ids"] == srv.engine.script and "ttft_ms" in d["dgxi"]["stats"]


def test_400s(srv):
    long = "word " * 5000
    cases = [
        {"messages": MSG, "n": 2},
        {"messages": MSG, "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
         "tool_choice": {"type": "function", "function": {"name": "g"}}},
        {"messages": MSG, "tool_choice": "required"},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
        {"messages": []},
        {"messages": MSG, "top_p": 0},
        {"messages": MSG, "stop": ["s"] * 17},
        {"messages": MSG, "stop_token_ids": list(range(20))},
        {"messages": MSG, "response_format": {"type": "json_object"}},
        {"messages": [{"role": "user", "content": long}]},
        {"messages": MSG, "max_tokens": 0},
    ]
    for body in cases:
        st, d = srv.post(CHAT, body)
        assert st == 400 and d["error"]["type"] == "invalid_request_error", (body, st, d)
    st, d = srv.post(CHAT, {"messages": [{"role": "user", "content": long}]})
    assert d["error"]["code"] == "context_length_exceeded"
    st, d = srv.post(CHAT, {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]})
    assert st == 200


def test_auth(srv):
    srv.cfg.api_key = "k1"
    assert srv.post(CHAT, {"messages": MSG})[0] == 401
    assert srv.post(CHAT, {"messages": MSG}, {"authorization": "Bearer k1"})[0] == 200
    assert srv.get("/health")[0] == 200


def test_completions(srv):
    srv.script("raw <think>text</think> out")
    st, d = srv.post("/v1/completions", {"prompt": "Once upon", "max_tokens": 100})
    assert st == 200 and d["choices"][0]["text"] == "raw <think>text</think> out" and d["object"] == "text_completion"
    st, d = srv.post("/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 2})
    assert d["choices"][0]["finish_reason"] == "length"
    assert srv.post("/v1/completions", {"prompt": "x", "echo": True})[0] == 400


def test_engine_error(srv):
    srv.engine.finish_error = (4, "boom")
    st, d = srv.post(CHAT, {"messages": MSG})
    assert st == 500 and "boom" in d["error"]["message"]
    st, ev = srv.sse(CHAT, {"messages": MSG, "stream": True})
    assert any(isinstance(d, dict) and "error" in d for _, d in ev) and ev[-1][1] == "[DONE]"
    srv.engine.finish_error = None


def test_cancel_on_disconnect(srv):
    srv.engine.script = srv.tok.encode("word " * 3000)  # ~5 s of fake generation
    body = json.dumps({"messages": MSG, "stream": True, "max_tokens": 3000}).encode()
    s = socket.create_connection(("127.0.0.1", srv.port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    got = b""
    while got.count(b"data:") < 5:
        got += s.recv(4096)
    s.close()
    sess = srv.engine.sessions[-1]
    for _ in range(100):
        if sess.cancelled_called:
            break
        time.sleep(0.05)
    assert sess.cancelled_called
    sess.thread.join(5)
    assert sess.finish_reason == "cancelled"


def test_cancel_on_disconnect_nonstream(srv):
    srv.engine.script = srv.tok.encode("word " * 3000)
    body = json.dumps({"messages": MSG, "max_tokens": 3000}).encode()
    s = socket.create_connection(("127.0.0.1", srv.port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    time.sleep(0.3)
    s.close()
    sess = srv.engine.sessions[-1]
    for _ in range(100):
        if sess.cancelled_called:
            break
        time.sleep(0.05)
    assert sess.cancelled_called


def test_overloaded(srv):
    srv.engine.hold = threading.Event()
    srv.cfg.max_queue = 2
    try:
        srv.engine.start([1], 5, [])
        srv.engine.start([1], 5, [])
        st, d = srv.post(CHAT, {"messages": MSG})
        assert st == 503 and d["error"]["type"] == "overloaded_error"
        st, d = srv.post("/v1/messages", {"messages": MSG, "max_tokens": 5})
        assert st == 529 and d["error"]["type"] == "overloaded_error"
    finally:
        srv.engine.hold.set()
        srv.cfg.max_queue = 16
        srv.engine.sessions[-1].thread.join(5)
