"""7.4.1 Anthropic SDK conformance (see conftest.py for live / fake mode)."""
import re

import anthropic
import pytest

from conftest import fake_only, max_seq

MODEL = "qwen"
NOTHINK = {"type": "disabled"}
T0 = {"temperature": 0}  # the 2.x SDK has no temperature argument any more; the server still reads it
WEATHER = {"name": "get_weather", "description": "Get the current weather for a city.",
           "input_schema": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                             "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                            "required": ["city"]}}
TIME = {"name": "get_time", "description": "Get the current local time in a city.",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
CALL_PARIS = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"


# required / any with a prompt no tool obviously fits: before 7.4 the forced prefix ended in a lone "=" token and the model
# invented names here ("ask_questions", "call_54f9..."); the prefix now ends at "<function" (server/convert.py).
OSLO_Q = "I am going to Oslo tomorrow."


def user(text):
    return [{"role": "user", "content": text}]


def test_create(E):
    E.script("Hello there!")
    m = E.ant().messages.create(model=MODEL, max_tokens=64, messages=user("Say hello in two words."), extra_body=T0,
                                thinking=NOTHINK)
    assert m.type == "message" and m.role == "assistant" and m.id.startswith("msg_")
    assert [b.type for b in m.content] == ["text"] and m.content[0].text.strip()
    assert m.stop_reason == "end_turn" and m.stop_sequence is None
    assert m.usage.input_tokens > 0 and 0 < m.usage.output_tokens <= 64


def test_stream_accumulates(E):
    E.script("Hello there!")
    with E.ant().messages.stream(model=MODEL, max_tokens=64, messages=user("Say hello in two words."), extra_body=T0,
                                 thinking=NOTHINK) as st:
        text = "".join(st.text_stream)
        m = st.get_final_message()
    assert text.strip() and m.content[0].text == text and m.stop_reason == "end_turn"
    assert m.usage.output_tokens > 0


def test_thinking_blocks(E):
    E.script("The user wants a greeting.\n</think>\n\nHello!")
    cl = E.ant()
    m = cl.messages.create(model=MODEL, max_tokens=2048, messages=user("Say hello."), extra_body=T0,
                           thinking={"type": "enabled", "budget_tokens": 1024})
    kinds = [b.type for b in m.content]
    assert kinds[0] == "thinking" and m.content[0].thinking.strip() and "text" in kinds
    E.script("The user wants a greeting.\n</think>\n\nHello!")
    with cl.messages.stream(model=MODEL, max_tokens=2048, messages=user("Say hello."), extra_body=T0,
                            thinking={"type": "enabled", "budget_tokens": 1024}) as st:
        evs = [e.type for e in st]
        m2 = st.get_final_message()
    assert "thinking" in evs and m2.content[0].type == "thinking" and m2.content[0].thinking.strip()
    assert m2.content[-1].type == "text" and m2.content[-1].text.strip()
    E.script("Hello!")
    m3 = cl.messages.create(model=MODEL, max_tokens=256, messages=user("Say hello."), extra_body=T0, thinking=NOTHINK)
    assert [b.type for b in m3.content] == ["text"]


def test_stop_sequences(E):
    E.script("1 2 3 4 5 6 7 8 9 10")
    for stream in (False, True):
        kw = dict(model=MODEL, max_tokens=128, extra_body=T0, thinking=NOTHINK, stop_sequences=["7", "seven"],
                  messages=user("Count from 1 to 20 with digits, separated by single spaces. Output only the numbers."))
        if stream:
            with E.ant().messages.stream(**kw) as st:
                m = st.get_final_message()
        else:
            m = E.ant().messages.create(**kw)
        assert m.stop_reason == "stop_sequence" and m.stop_sequence == "7"
        assert "7" not in m.content[0].text and m.content[0].text.strip().startswith("1 2 3")


def test_max_tokens(E):
    E.script("word " * 50, eos=False)
    m = E.ant().messages.create(model=MODEL, max_tokens=6, extra_body=T0, thinking=NOTHINK,
                                messages=user("Write a long essay about the history of the bicycle."))
    assert m.stop_reason == "max_tokens" and m.usage.output_tokens == 6


def test_tool_use_loop(E):
    cl = E.ant()
    msgs = user("What's the weather in Paris right now? Use the tool, then answer in one sentence.")
    E.script(CALL_PARIS)
    with cl.messages.stream(model=MODEL, max_tokens=512, extra_body=T0, thinking=NOTHINK, tools=[WEATHER],
                            messages=msgs) as st:
        m = st.get_final_message()
    assert m.stop_reason == "tool_use"
    tu = [b for b in m.content if b.type == "tool_use"]
    assert len(tu) == 1 and tu[0].name == "get_weather" and tu[0].input.get("city") == "Paris"
    assert tu[0].id.startswith("toolu_")
    msgs = msgs + [{"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in m.content]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0].id,
                                                 "content": '{"city": "Paris", "temperature": 21, "conditions": "sunny"}'}]}]
    E.script("It is sunny and 21 degrees in Paris.")
    m = cl.messages.create(model=MODEL, max_tokens=512, extra_body=T0, thinking=NOTHINK, tools=[WEATHER], messages=msgs)
    assert m.stop_reason == "end_turn" and "21" in "".join(b.text for b in m.content if b.type == "text")


def test_tool_choice(E):
    cl = E.ant()
    E.script("=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>")
    m = cl.messages.create(model=MODEL, max_tokens=256, extra_body=T0, tools=[WEATHER, TIME], tool_choice={"type": "any"},
                           messages=user(OSLO_Q))
    tu = [b for b in m.content if b.type == "tool_use"]
    assert m.stop_reason == "tool_use" and tu and all(b.name in ("get_weather", "get_time") for b in tu)
    E.script("<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>")
    m = cl.messages.create(model=MODEL, max_tokens=256, extra_body=T0, tools=[WEATHER, TIME],
                           tool_choice={"type": "tool", "name": "get_time"}, messages=user("I am going to Oslo tomorrow."))
    tu = [b for b in m.content if b.type == "tool_use"]
    assert m.stop_reason == "tool_use" and [b.name for b in tu] == ["get_time"] and tu[0].input == {"city": "Oslo"}
    E.script("I cannot check the weather, but Oslo is cold in winter.")
    m = cl.messages.create(model=MODEL, max_tokens=256, extra_body=T0, thinking=NOTHINK, tools=[WEATHER],
                           tool_choice={"type": "none"}, messages=user("What's the weather in Oslo?"))
    assert m.stop_reason in ("end_turn", "max_tokens") and all(b.type == "text" for b in m.content)


def test_count_tokens(E):
    E.script("Hi.")
    cl = E.ant()
    kw = dict(model=MODEL, system="You are terse.", tools=[WEATHER], messages=user("What's the weather in Paris?"),
              thinking=NOTHINK)
    n = cl.messages.count_tokens(**kw).input_tokens
    m = cl.messages.create(max_tokens=8, extra_body=T0, **kw)
    assert n > 0 and n == m.usage.input_tokens


def test_errors(E):
    with pytest.raises(anthropic.BadRequestError):
        E.ant().messages.create(model=MODEL, max_tokens=8, messages=[])
    with pytest.raises(anthropic.BadRequestError):
        E.ant().messages.create(model=MODEL, max_tokens=8, messages=user("hello " * (max_seq(E) + 1000)))


def test_prompt_too_long(E):
    """8.7: Anthropic's own wording, which Claude Code (2.1.334) matches with /^prompt is too long: \\d+ tokens > \\d+ maximum$/
    and parses for its reactive compaction; the SDK surfaces it as BadRequestError with the body intact."""
    ms = max_seq(E)
    msgs = user("hello " * (ms + 1000))
    P = E.ant().messages.count_tokens(model=MODEL, messages=msgs).input_tokens  # count_tokens itself never refuses
    with pytest.raises(anthropic.BadRequestError) as ei:
        E.ant().messages.create(model=MODEL, max_tokens=8, messages=msgs)
    err = ei.value
    assert err.status_code == 400 and err.body["type"] == "error" and err.body["error"]["type"] == "invalid_request_error"
    msg = err.body["error"]["message"]
    assert re.match(r"^prompt is too long: \d+ tokens > \d+ maximum$", msg), msg
    assert msg == f"prompt is too long: {P} tokens > {ms - 1} maximum"
    assert "prompt is too long" in str(err)


def test_auth_401(E):
    if E.live and not E.key:
        pytest.skip("the live server has no API key configured")
    if not E.live:
        E.cfg.api_key = "sekrit"
    try:
        with pytest.raises(anthropic.AuthenticationError) as ei:
            E.ant(api_key="wrong").messages.create(model=MODEL, max_tokens=8, messages=user("hi"))
        assert ei.value.status_code == 401 and ei.value.body["error"]["type"] == "authentication_error"
    finally:
        if not E.live:
            E.cfg.api_key = ""


def test_overloaded_error(E):
    fake_only(E)
    E.cfg.max_queue = 0
    with pytest.raises(anthropic.APIStatusError) as ei:
        E.ant().messages.create(model=MODEL, max_tokens=8, messages=user("hi"))
    assert ei.value.status_code == 529 and ei.value.body["error"]["type"] == "overloaded_error"
    assert ei.value.body["type"] == "error"
