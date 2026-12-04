"""7.4.1 OpenAI SDK conformance (see conftest.py for live / fake mode)."""
import json
import math
import time

import openai
import pytest

from conftest import SERVED_NAME, fake_only, live_only, max_seq

NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city"]}}}
TIME = {"type": "function", "function": {
    "name": "get_time", "description": "Get the current local time in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
CALL_PARIS = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
CALL_ROME = "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"


# required / any with a prompt no tool obviously fits: before 7.4 the forced prefix ended in a lone "=" token and the model
# invented names here ("ask_questions", "call_54f9..."); the prefix now ends at "<function" (server/convert.py).
OSLO_Q = "I am going to Oslo tomorrow."


def user(text):
    return [{"role": "user", "content": text}]


def model(E):
    return SERVED_NAME


# ------------------------------------------------------------------------------------------------------------ basics
def test_models_list(E):
    ms = E.oai().models.list()
    ids = [m.id for m in ms.data]
    assert ids == [SERVED_NAME]
    assert getattr(ms.data[0], "max_model_len", None) == max_seq(E)  # 8.7: max_seq (131072 deployed)


def test_chat_nonstream(E):
    E.script("Hello there!", eos=True)
    r = E.oai().chat.completions.create(model=model(E), messages=user("Say hello in two words."), temperature=0,
                                        max_tokens=64, extra_body=NOTHINK)
    c = r.choices[0]
    assert r.object == "chat.completion" and r.id.startswith("chatcmpl-")
    assert c.message.role == "assistant" and c.message.content.strip()
    assert c.finish_reason == "stop"
    assert r.usage.prompt_tokens > 0 and 0 < r.usage.completion_tokens <= 64
    assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens


def test_chat_stream_and_include_usage(E):
    E.script("Hello there!", eos=True)
    st = E.oai().chat.completions.create(model=model(E), messages=user("Say hello in two words."), temperature=0,
                                         max_tokens=64, stream=True, stream_options={"include_usage": True},
                                         extra_body=NOTHINK)
    text, finish, usage, n = "", None, None, 0
    for ch in st:
        n += 1
        if ch.choices:
            text += ch.choices[0].delta.content or ""
            finish = ch.choices[0].finish_reason or finish
        else:
            usage = ch.usage
    assert text.strip() and finish == "stop" and n >= 3
    assert usage is not None and usage.completion_tokens > 0 and usage.prompt_tokens > 0
    # without include_usage there is no usage chunk
    st = E.oai().chat.completions.create(model=model(E), messages=user("Say hello."), temperature=0, max_tokens=16,
                                         stream=True, extra_body=NOTHINK)
    assert all(ch.choices for ch in st)


def test_reasoning_content_on_and_off(E):
    E.script("The user wants a greeting.\n</think>\n\nHello!")
    r = E.oai().chat.completions.create(model=model(E), messages=user("Say hello."), temperature=0, max_tokens=2048)
    m = r.choices[0].message
    assert getattr(m, "reasoning_content", None), "thinking is on by default: reasoning_content expected"
    assert "</think>" not in (m.content or "") and "<think>" not in (m.content or "")
    # streamed reasoning deltas
    E.script("The user wants a greeting.\n</think>\n\nHello!")
    st = E.oai().chat.completions.create(model=model(E), messages=user("Say hello."), temperature=0, max_tokens=2048,
                                         stream=True)
    rs = "".join(getattr(ch.choices[0].delta, "reasoning_content", None) or "" for ch in st if ch.choices)
    assert rs.strip()
    E.script("Hello!")
    r = E.oai().chat.completions.create(model=model(E), messages=user("Say hello."), temperature=0, max_tokens=256,
                                        extra_body=NOTHINK)
    m = r.choices[0].message
    assert not getattr(m, "reasoning_content", None) and m.content.strip()


@pytest.mark.parametrize("stop", ["7", ["7", "seven"]])
def test_stop_strings(E, stop):
    E.script("1 2 3 4 5 6 7 8 9 10")
    r = E.oai().chat.completions.create(
        model=model(E), messages=user("Count from 1 to 20 with digits, separated by single spaces. Output only the numbers."),
        temperature=0, max_tokens=128, stop=stop, extra_body=NOTHINK)
    c = r.choices[0]
    assert c.finish_reason == "stop"
    assert "7" not in c.message.content and c.message.content.strip().startswith("1 2 3")


def test_max_tokens_length(E):
    E.script("word " * 50, eos=False)
    for stream in (False, True):
        kw = dict(model=model(E), messages=user("Write a long essay about the history of the bicycle."), temperature=0,
                  max_tokens=7, extra_body=NOTHINK)
        if not stream:
            r = E.oai().chat.completions.create(**kw)
            assert r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 7
        else:
            fin, u = None, None
            for ch in E.oai().chat.completions.create(stream=True, stream_options={"include_usage": True}, **kw):
                if ch.choices:
                    fin = ch.choices[0].finish_reason or fin
                else:
                    u = ch.usage
            assert fin == "length" and u.completion_tokens == 7
    # max_completion_tokens is the same knob
    r = E.oai().chat.completions.create(model=model(E), messages=user("Write a long essay about bicycles."), temperature=0,
                                        max_completion_tokens=5, extra_body=NOTHINK)
    assert r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 5


# ------------------------------------------------------------------------------------------------------------ tools
def _weather_args(call):
    assert call.type == "function" and call.id.startswith("call_")
    assert call.function.name == "get_weather"
    a = json.loads(call.function.arguments)
    assert isinstance(a, dict) and isinstance(a.get("city"), str)
    return a


def test_tools_auto(E):
    E.script(CALL_PARIS)
    for stream in (False, True):
        kw = dict(model=model(E), messages=user("What's the weather in Paris right now? Use the tool."), tools=[WEATHER],
                  temperature=0, max_tokens=512, extra_body=NOTHINK)
        if not stream:
            r = E.oai().chat.completions.create(**kw)
            c = r.choices[0]
            assert c.finish_reason == "tool_calls" and len(c.message.tool_calls) == 1
            assert _weather_args(c.message.tool_calls[0])["city"] == "Paris"
        else:
            calls, fin = [], None
            for ch in E.oai().chat.completions.create(stream=True, **kw):
                d = ch.choices[0].delta
                calls += d.tool_calls or []
                fin = ch.choices[0].finish_reason or fin
            assert fin == "tool_calls" and len(calls) == 1 and calls[0].index == 0
            assert json.loads(calls[0].function.arguments)["city"] == "Paris"


def test_tools_required_and_named(E):
    E.script("=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>")
    r = E.oai().chat.completions.create(model=model(E), messages=user(OSLO_Q), tools=[WEATHER, TIME],
                                        tool_choice="required", temperature=0, max_tokens=256)
    c = r.choices[0]
    assert c.finish_reason == "tool_calls" and c.message.tool_calls
    assert c.message.tool_calls[0].function.name in ("get_weather", "get_time")
    E.script("<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>")
    r = E.oai().chat.completions.create(model=model(E), messages=user("I am going to Oslo tomorrow."), tools=[WEATHER, TIME],
                                        tool_choice={"type": "function", "function": {"name": "get_time"}}, temperature=0,
                                        max_tokens=256)
    c = r.choices[0]
    assert c.finish_reason == "tool_calls" and [t.function.name for t in c.message.tool_calls] == ["get_time"]
    assert json.loads(c.message.tool_calls[0].function.arguments)["city"] == "Oslo"


def test_tools_none(E):
    E.script("I cannot check live weather, but Paris is usually mild.")
    r = E.oai().chat.completions.create(model=model(E), messages=user("What's the weather in Paris?"), tools=[WEATHER],
                                        tool_choice="none", temperature=0, max_tokens=256, extra_body=NOTHINK)
    c = r.choices[0]
    assert not c.message.tool_calls and c.finish_reason in ("stop", "length") and c.message.content


def test_parallel_calls(E):
    E.script(CALL_PARIS + "\n" + CALL_ROME)
    r = E.oai().chat.completions.create(
        model=model(E), messages=user("Get the current weather for Paris and for Rome. Call the tool once per city, in parallel."),
        tools=[WEATHER], temperature=0, max_tokens=512, extra_body=NOTHINK)
    c = r.choices[0]
    assert c.finish_reason == "tool_calls" and len(c.message.tool_calls) == 2
    assert sorted(_weather_args(t)["city"] for t in c.message.tool_calls) == ["Paris", "Rome"]
    assert len({t.id for t in c.message.tool_calls}) == 2


def test_multi_turn_tool_loop(E):
    cl = E.oai()
    msgs = user("What's the weather in Paris right now? Use the tool, then answer in one sentence.")
    E.script(CALL_PARIS)
    r = cl.chat.completions.create(model=model(E), messages=msgs, tools=[WEATHER], temperature=0, max_tokens=512,
                                   extra_body=NOTHINK)
    m = r.choices[0].message
    assert r.choices[0].finish_reason == "tool_calls"
    msgs.append(m.model_dump(exclude_none=True))
    for t in m.tool_calls:
        msgs.append({"role": "tool", "tool_call_id": t.id,
                     "content": json.dumps({"city": "Paris", "temperature": 21, "conditions": "sunny"})})
    E.script("It is sunny and 21 degrees in Paris.")
    r = cl.chat.completions.create(model=model(E), messages=msgs, tools=[WEATHER], temperature=0, max_tokens=512,
                                   extra_body=NOTHINK)
    c = r.choices[0]
    assert c.finish_reason == "stop" and not c.message.tool_calls and "21" in c.message.content


# ------------------------------------------------------------------------------------------------------------ completions
def test_completions(E):
    E.script(" Paris.", eos=True)
    cl = E.oai()
    r = cl.completions.create(model=model(E), prompt="The capital of France is", max_tokens=8, temperature=0)
    assert r.object == "text_completion" and r.choices[0].text and r.usage.completion_tokens <= 8
    assert r.choices[0].finish_reason in ("stop", "length")
    text = "".join(ch.choices[0].text for ch in cl.completions.create(model=model(E), prompt="The capital of France is",
                                                                         max_tokens=8, temperature=0, stream=True)
                   if ch.choices)
    assert text == r.choices[0].text


# ------------------------------------------------------------------------------------------------------------ logprobs (7.4.5)
def test_chat_logprobs(E):
    E.script("Hello there, friend.")
    for stream in (False, True):
        kw = dict(model=model(E), messages=user("Say hello in three words."), temperature=0, max_tokens=12, logprobs=True,
                  top_logprobs=3, extra_body=NOTHINK)
        if not stream:
            r = E.oai().chat.completions.create(**kw)
            ent = r.choices[0].logprobs.content
            n = r.usage.completion_tokens
            text = r.choices[0].message.content
        else:
            ent, text, n = [], "", None
            for ch in E.oai().chat.completions.create(stream=True, stream_options={"include_usage": True}, **kw):
                if not ch.choices:
                    n = ch.usage.completion_tokens
                    continue
                text += ch.choices[0].delta.content or ""
                if ch.choices[0].logprobs and ch.choices[0].logprobs.content:
                    ent += ch.choices[0].logprobs.content
        assert len(ent) == n > 0
        for e in ent:
            assert e.logprob <= 0 and len(e.top_logprobs) == 3 and bytes(e.bytes).decode("utf-8", "replace") == e.token
            tl = [t.logprob for t in e.top_logprobs]
            assert tl == sorted(tl, reverse=True) and sum(math.exp(v) for v in tl) <= 1 + 1e-4
            assert e.token == e.top_logprobs[0].token and abs(e.logprob - tl[0]) < 1e-6  # greedy: chosen == top 1
        assert "".join(e.token for e in ent).startswith(text)


def test_completions_logprobs(E):
    E.script(" Paris.", eos=True)
    r = E.oai().completions.create(model=model(E), prompt="The capital of France is", max_tokens=6, temperature=0,
                                   logprobs=2)
    lp = r.choices[0].logprobs
    assert len(lp.tokens) == len(lp.token_logprobs) == len(lp.top_logprobs) == r.usage.completion_tokens
    assert all(v <= 0 for v in lp.token_logprobs) and all(len(d) <= 2 for d in lp.top_logprobs)
    assert lp.text_offset[0] == 0 and lp.text_offset == sorted(lp.text_offset)


def test_logprobs_bad_requests(E):
    with pytest.raises(openai.BadRequestError):
        E.oai().chat.completions.create(model=model(E), messages=user("hi"), logprobs=True, top_logprobs=21, max_tokens=4)
    with pytest.raises(openai.BadRequestError):
        E.oai().chat.completions.create(model=model(E), messages=user("hi"), top_logprobs=2, max_tokens=4)


# ------------------------------------------------------------------------------------------------------------ responses (7.4.5)
def test_responses(E):
    E.script("Hello!")
    cl = E.oai()
    r = cl.responses.create(model=model(E), input="Say hello in one word.", instructions="Be brief.", max_output_tokens=64,
                            temperature=0, reasoning={"effort": "none"})
    assert r.status == "completed" and r.output_text.strip() and r.usage.output_tokens > 0
    E.script("Thinking.\n</think>\n\nHello!")
    with cl.responses.stream(model=model(E), input=[{"role": "user", "content": "Say hello in one word."}],
                             max_output_tokens=2048, temperature=0) as st:
        kinds = [ev.type for ev in st]
        final = st.get_final_response()
    assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
    assert "response.output_text.delta" in kinds and final.output_text.strip()
    assert [o.type for o in final.output] == ["reasoning", "message"]
    E.script("word " * 40, eos=False)
    r = cl.responses.create(model=model(E), input="Write a long story.", max_output_tokens=5, temperature=0,
                            reasoning={"effort": "none"})
    assert r.status == "incomplete" and r.incomplete_details.reason == "max_output_tokens" and r.usage.output_tokens == 5


# ------------------------------------------------------------------------------------------------------------ errors
def test_context_overflow_is_bad_request(E):
    n = max_seq(E) + 1000
    with pytest.raises(openai.BadRequestError) as ei:
        E.oai().chat.completions.create(model=model(E), messages=user("hello " * n), max_tokens=8)
    assert ei.value.status_code == 400 and ei.value.code == "context_length_exceeded"
    assert ei.value.type == "invalid_request_error" and f"{max_seq(E)} tokens" in ei.value.message
    with pytest.raises(openai.BadRequestError) as ei:
        E.oai().completions.create(model=model(E), prompt="hello " * n, max_tokens=8)
    assert ei.value.code == "context_length_exceeded"


def test_bad_request_shapes(E):
    with pytest.raises(openai.BadRequestError):
        E.oai().chat.completions.create(model=model(E), messages=[], max_tokens=4)
    with pytest.raises(openai.BadRequestError):
        E.oai().chat.completions.create(model=model(E), messages=user("hi"), n=2, max_tokens=4)
    with pytest.raises(openai.BadRequestError):
        E.oai().chat.completions.create(model=model(E), messages=user("hi"), tools=[WEATHER],
                                        tool_choice={"type": "function", "function": {"name": "nope"}}, max_tokens=4)


def test_auth_401(E):
    if E.live and not E.key:
        pytest.skip("the live server has no API key configured")
    if not E.live:
        E.cfg.api_key = "sekrit"
        E.key = "sekrit"
    try:
        with pytest.raises(openai.AuthenticationError) as ei:
            E.oai(api_key="wrong").chat.completions.create(model=model(E), messages=user("hi"), max_tokens=4)
        assert ei.value.status_code == 401
        E.script("ok")
        r = E.oai().chat.completions.create(model=model(E), messages=user("hi"), max_tokens=4, extra_body=NOTHINK)
        assert r.choices[0].message.content is not None
    finally:
        if not E.live:
            E.cfg.api_key = ""
            E.key = ""


def test_overloaded_503(E):
    fake_only(E)
    E.cfg.max_queue = 0
    with pytest.raises(openai.InternalServerError) as ei:
        E.oai().chat.completions.create(model=model(E), messages=user("hi"), max_tokens=4)
    assert ei.value.status_code == 503 and ei.value.body["type"] == "overloaded_error"


# ------------------------------------------------------------------------------------------------------------ disconnect
def test_disconnect_frees_the_engine(E):
    E.script("word " * 3000, eos=False)
    if not E.live:
        E.engine.script = E.engine.script  # long script; the fake replays 3 tokens / 5 ms
    cl = E.oai()
    st = cl.chat.completions.create(model=model(E), messages=user("Write a very long story about a lighthouse keeper."),
                                    temperature=0, max_tokens=3000, stream=True, extra_body=NOTHINK)
    n = 0
    for _ in st:
        n += 1
        if n >= 5:
            break
    st.close()
    t0 = time.perf_counter()
    E.script("ok")
    r = cl.chat.completions.with_raw_response.create(model=model(E), messages=user("Say ok."), temperature=0, max_tokens=8,
                                                     extra_body=NOTHINK, extra_headers={"x-dgxi-debug": "1"})
    body = json.loads(r.text)
    queue_ms = body["dgxi"]["stats"].get("queue_ms", 0)
    assert queue_ms < 200, f"the next request waited {queue_ms:.0f} ms in the queue"
    assert time.perf_counter() - t0 < 30
