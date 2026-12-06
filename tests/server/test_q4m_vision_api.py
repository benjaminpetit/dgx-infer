"""Image input of qwen4_moe through the three front ends, against the FakeEngine (server/vision_api_q4m.py, the q4m hooks of the shared handlers):
parsing of the content parts, the token expansion and offsets, the hand-off to the engine (images=[(offset, grid_h, grid_w, key, pixels)]), limits and
400s, text requests unchanged, and the other model's behaviour unchanged. CPU only; the decode / preprocess code is the real one (torch, torchvision, PIL).
Run: MODEL=<qwen4 dir> tools/eval/layer_diff/run.sh pycpu -m pytest -q tests/server/test_q4m_vision_api.py"""
import base64
import io
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("PIL.Image")
from PIL import Image  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from server import vision_q4m as v  # noqa: E402
from server.app import build_app  # noqa: E402
from server.config import parse_args  # noqa: E402
from server.engine import FakeEngine, FakeHost  # noqa: E402
from server.engine_q4m import Q4mFakeEngine, check_images  # noqa: E402

PAD, VS, VE = 248056, 248053, 248054
CHAT, MSGS, RESP = "/v1/chat/completions", "/v1/messages", "/v1/responses"


def png(w=300, h=200, seed=0, mode="RGB", **kw):
    a = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    im = Image.fromarray(a).convert(mode)
    b = io.BytesIO()
    im.save(b, "PNG", **kw)
    return b.getvalue()


def durl(data, mt="image/png"):
    return f"data:{mt};base64," + base64.b64encode(data).decode()


@pytest.fixture(scope="module")
def mk(q4m_dir, q4_tok, q4_tpl):
    if not os.path.exists(os.path.join(q4m_dir, "preprocessor_config.json")):
        pytest.skip("no preprocessor_config.json in the q4m model directory")

    def make(max_seq=32768, **limits):
        saved = {k: getattr(v.LIMITS, k) for k in limits}
        v.configure(**limits)
        try:
            app = build_app(parse_args(["--model", q4m_dir, "--fake", "--max-seq", str(max_seq)]), tok=q4_tok, template=q4_tpl)
        finally:
            v.configure(**saved)
        return app
    return make


@pytest.fixture
def app(mk):
    return mk()


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


def last(app):
    s = app.state.host.eng.sessions[-1]
    return s, s.kwargs


def expected_ids(tpl, messages, imgs, **kw):
    """The reference construction: ONE pad per image from the template, each expanded to n_tokens in token space (processing_qwen4._expand_pad_ids)."""
    ids = tpl.prompt_ids(messages, **kw)
    out, k = [], 0
    for t in ids:
        if t == PAD:
            out.extend([PAD] * imgs[k].n_tokens)
            k += 1
        else:
            out.append(t)
    assert k == len(imgs)
    return out


def proc(q4m_dir, data):
    return VS_SVC(q4m_dir).process_bytes(data)


_svc = {}


def VS_SVC(d):
    if d not in _svc:
        _svc[d] = v.VisionService(d, v.VisionLimits(max_source_pixels=0))
    return _svc[d]


def check_rows(prompt, images):
    for off, gh, gw, key, px in images:
        n = gh * gw // 4
        assert prompt[off - 1] == VS and prompt[off + n] == VE and set(prompt[off:off + n]) == {PAD}
    assert len([t for t in prompt if t == PAD]) == sum(gh * gw // 4 for _, gh, gw, _, _ in images)


# ---- OpenAI chat completions
def test_openai_image_hand_off_and_ids(client, app, q4m_dir, q4_tpl):
    data = png(300, 200)
    p = proc(q4m_dir, data)
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"},
                                                      {"type": "image_url", "image_url": {"url": durl(data), "detail": "high"}},
                                                      {"type": "text", "text": " Answer briefly."}]}]}
    r = client.post(CHAT, json=body)
    assert r.status_code == 200, r.text
    s, kw = last(app)
    imgs = kw["images"]
    assert len(imgs) == 1 and len(imgs[0]) == 5
    off, gh, gw, key, px = imgs[0]
    assert (gh, gw) == (14, 20) and p.n_tokens == 70 and (gh, gw, key) == (p.grid_h, p.grid_w, p.key)
    assert isinstance(off, int) and isinstance(key, int) and 0 <= key < 2 ** 64
    assert px.dtype == np.float32 and px.flags["C_CONTIGUOUS"] and px.shape == (14 * 20, 1536) and np.array_equal(px, p.pixels)
    want = expected_ids(q4_tpl, [{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"}, {"type": "image"},
                                                               {"type": "text", "text": " Answer briefly."}]}], [p])
    assert app.state.host.eng.last_images is imgs
    u = r.json()["usage"]
    assert u["prompt_tokens"] == len(want)                       # the expanded image tokens are part of the prompt
    assert s.stats()["prompt_tokens"] == len(want)
    assert want[off - 1] == VS and want[off:off + 70] == [PAD] * 70 and want[off + 70] == VE and off == want.index(PAD)
    assert "images" in kw and kw["spec"] is True


def test_openai_ids_equal_the_reference_construction(client, app, q4m_dir, q4_tpl, q4_tok):
    """The prompt the engine receives == the template's ids with the pad expanded (checked through debug ids, which are the generated ones; so the prompt is
    taken from the fake engine's session)."""
    data = png(100, 100, seed=2)
    p = proc(q4m_dir, data)
    r = client.post(CHAT, json={"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(data)}}]}], "max_tokens": 5})
    assert r.status_code == 200
    s, kw = last(app)
    prompt = app.state.host.eng.last_prompt
    assert prompt == expected_ids(q4_tpl, [{"role": "user", "content": [{"type": "image"}]}], [p])
    check_rows(prompt, kw["images"])
    assert kw["images"][0][0] == prompt.index(PAD)


def test_openai_literal_pad_text_stays_text(client, app, q4m_dir, q4_tpl):
    data = png(64, 64, seed=3)
    txt = "<|image_pad|> and <|vision_start|><|image_pad|><|vision_end|> <|im_end|> end"
    r = client.post(CHAT, json={"messages": [{"role": "user", "content": [{"type": "text", "text": txt}, {"type": "image_url", "image_url": durl(data)}]}]})
    assert r.status_code == 200, r.text
    prompt = app.state.host.eng.last_prompt
    n = proc(q4m_dir, data).n_tokens
    # the typed pad strings are ordinary BPE text: exactly ONE run of n pads (the image) exists, and the ids before it hold no control id for them
    off = last(app)[1]["images"][0][0]
    assert prompt[:off - 1].count(PAD) == 0 and prompt[off + n + 1:].count(PAD) == 0 and prompt[:off - 1].count(VS) == 0
    # the same user text without an image is the plain text path (and never a control token)
    r = client.post(CHAT, json={"messages": [{"role": "user", "content": txt}]})
    assert r.status_code == 200
    assert PAD not in app.state.host.eng.last_prompt and "images" not in last(app)[1]


def test_openai_two_images_and_tool_result_order(client, app, q4m_dir, q4_tpl):
    A, B, C = png(64, 64, seed=10), png(96, 80, seed=11), png(48, 48, seed=12)
    pa, pb, pc_ = (proc(q4m_dir, x) for x in (A, B, C))
    img = lambda d: {"type": "image_url", "image_url": {"url": durl(d)}}  # noqa: E731
    msgs = [{"role": "user", "content": [{"type": "text", "text": "two cities"}, img(A)]},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                                                                {"id": "t2", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t2", "content": [img(B)]},            # arrives first, renders second (the encoder re-orders by tool_call id)
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "res "}, img(C)]}]
    r = client.post(CHAT, json={"messages": msgs})
    assert r.status_code == 200, r.text
    imgs = last(app)[1]["images"]
    assert [i[3] for i in imgs] == [pa.key, pc_.key, pb.key]           # prompt order: user A, tool t1 (C), tool t2 (B)
    prompt = app.state.host.eng.last_prompt
    check_rows(prompt, imgs)
    assert [i[0] for i in imgs] == sorted(i[0] for i in imgs)
    ref = [{"role": "user", "content": [{"type": "text", "text": "two cities"}, {"type": "image"}]},
           {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}},
                                                               {"id": "t2", "type": "function", "function": {"name": "f", "arguments": {}}}]},
           {"role": "tool", "tool_call_id": "t2", "content": [{"type": "image"}]},
           {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "res "}, {"type": "image"}]}]
    assert prompt == expected_ids(q4_tpl, ref, [pa, pc_, pb])


def test_openai_same_image_twice_and_system_and_assistant_parts(client, app, q4m_dir, q4_tpl):
    A = png(64, 64, seed=20)
    p = proc(q4m_dir, A)
    img = {"type": "image_url", "image_url": {"url": durl(A)}}
    msgs = [{"role": "system", "content": [{"type": "text", "text": "sys "}, img]}, {"role": "user", "content": [img, img]},
            {"role": "assistant", "content": [{"type": "text", "text": "  seen "}, img, {"type": "text", "text": " twice  "}]}, {"role": "user", "content": "ok"}]
    assert client.post(CHAT, json={"messages": msgs}).status_code == 200
    imgs = last(app)[1]["images"]
    assert len(imgs) == 4 and len({i[3] for i in imgs}) == 1 and all(i[4] is imgs[0][4] for i in imgs)  # one preprocessing, one array, four rows
    ref = [{"role": "system", "content": [{"type": "text", "text": "sys "}, {"type": "image"}]}, {"role": "user", "content": [{"type": "image"}, {"type": "image"}]},
           {"role": "assistant", "content": [{"type": "text", "text": "  seen "}, {"type": "image"}, {"type": "text", "text": " twice  "}]},
           {"role": "user", "content": "ok"}]
    assert app.state.host.eng.last_prompt == expected_ids(q4_tpl, ref, [p] * 4)


def test_openai_effort_and_thinking_pass_through(client, app, q4m_dir, q4_tpl):
    A = png(64, 64, seed=21)
    p = proc(q4m_dir, A)
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(A)}}]}], "reasoning_effort": "low"}
    assert client.post(CHAT, json=body).status_code == 200
    assert app.state.host.eng.last_prompt == expected_ids(q4_tpl, [{"role": "user", "content": [{"type": "image"}]}], [p], reasoning_effort="low")
    body["chat_template_kwargs"] = {"enable_thinking": False}
    del body["reasoning_effort"]
    assert client.post(CHAT, json=body).status_code == 200
    assert app.state.host.eng.last_prompt == expected_ids(q4_tpl, [{"role": "user", "content": [{"type": "image"}]}], [p], enable_thinking=False)


def test_snap_points_are_computed_on_the_expanded_ids(client, app, q4m_dir, q4_tok):
    A = png(1000, 900, seed=30)
    p = proc(q4m_dir, A)
    assert p.n_tokens > 800
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(A)}}, {"type": "text", "text": "describe"}]},
            {"role": "assistant", "content": "A picture."}, {"role": "user", "content": "more"}]
    assert client.post(CHAT, json={"messages": msgs}).status_code == 200
    s, kw = last(app)
    prompt = app.state.host.eng.last_prompt
    want = q4_tok.snap_points(prompt, q4_tok.token_to_id("<|im_start|>"))
    assert kw["snap_at"] == want and want and max(want) > p.n_tokens  # a boundary that exists only because of the expansion
    off, gh, gw = kw["images"][0][:3]
    assert all(not (off <= b < off + gh * gw // 4) for b in kw["snap_at"])  # none inside the image rows (they sit before an <|im_start|>)
    assert all(b % 64 == 0 for b in kw["snap_at"])


def test_text_request_is_unchanged(client, app, q4m_dir, q4_tpl):
    for body in ({"messages": [{"role": "user", "content": "hello"}]},
                 {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}):
        r = client.post(CHAT, json=body)
        assert r.status_code == 200
        s, kw = last(app)
        assert "images" not in kw                                      # the engine is called exactly as before
        assert app.state.host.eng.last_images is None
    ids = q4_tpl.prompt_ids([{"role": "user", "content": "hello"}])
    client.post(CHAT, json={"messages": [{"role": "user", "content": "hello"}]})
    assert app.state.host.eng.last_prompt == ids
    assert client.post(CHAT, json={"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": 2}).status_code in (200, 400)  # unchanged rules


def bad(client, path, body, status=400):
    r = client.post(path, json=body)
    assert r.status_code == status, (r.status_code, r.text)
    return r.json()


def test_openai_400s(mk):
    A = png(64, 64)
    img = {"type": "image_url", "image_url": {"url": durl(A)}}
    u = lambda *parts: {"messages": [{"role": "user", "content": list(parts)}]}  # noqa: E731
    with TestClient(mk(max_count=2, max_bytes=len(A) + 100, max_source_pixels=500_000)) as c:
        j = bad(c, CHAT, dict(u(img), logprobs=True))
        assert j["error"]["type"] == "invalid_request_error" and "logprobs are not supported with images" in j["error"]["message"] and j["error"]["param"] == "logprobs"
        for part, why in [({"type": "video_url", "video_url": {"url": "x"}}, "video input is not supported"), ({"type": "video"}, "video input"),
                          ({"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}, "input_audio input is not supported"),
                          ({"type": "file", "file": {}}, "file input is not supported"), ({"type": "document"}, "document input")]:
            j = bad(c, CHAT, u(img, part))
            assert why in j["error"]["message"] and j["error"]["type"] == "invalid_request_error", j
        assert "video input" in bad(c, CHAT, u({"type": "video_url", "video_url": {"url": "x"}}))["error"]["message"]  # also without an image
        j = bad(c, CHAT, u(img, img, img))
        assert "at most 2 images per request" in j["error"]["message"] and "--image-max-count" in j["error"]["message"]
        j = bad(c, CHAT, u({"type": "image_url", "image_url": {"url": durl(png(200, 200, seed=5))}}))
        assert "byte limit" in j["error"]["message"] and "--image-max-bytes-mib" in j["error"]["message"]
        j = bad(c, CHAT, u({"type": "image_url", "image_url": {"url": durl(png(900, 900, seed=1)) }}))
        assert "limit" in j["error"]["message"]
        j = bad(c, CHAT, u({"type": "image_url", "image_url": {"url": "data:image/png;base64,@@not base64@@"}}))
        assert "not valid base64" in j["error"]["message"]
        j = bad(c, CHAT, u({"type": "image_url", "image_url": {"url": durl(b"definitely not an image")}}))
        assert "Failed to load image" in j["error"]["message"]
        j = bad(c, CHAT, u({"type": "image_url", "image_url": {"url": durl(b"<svg xmlns='http://www.w3.org/2000/svg'/>", "image/svg+xml")}}))
        assert "Failed to load image" in j["error"]["message"]
        j = bad(c, CHAT, u({"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}))
        assert "--image-fetch" in j["error"]["message"] and "data:" in j["error"]["message"] and j["error"]["code"] == "image_url_fetch_disabled"
        for url in ("file:///etc/passwd", "/etc/passwd", "ftp://x/y.png", ""):
            bad(c, CHAT, u({"type": "image_url", "image_url": {"url": url}}))
        bad(c, CHAT, u({"type": "image_url", "image_url": {}}))
        bad(c, CHAT, u({"type": "image_url"}))
        bad(c, CHAT, u({"type": "image_url", "image_url": 5}))
        bad(c, CHAT, u({"type": "image", "image": "x"}))
        j = bad(c, CHAT, u({"type": "image_url", "image_url": {"url": durl(png(3000, 10, seed=1))}}))  # aspect ratio 300
        assert "aspect ratio" in j["error"]["message"] or "limit" in j["error"]["message"]
    with TestClient(mk(max_count=0)) as c:
        assert "turned off" in bad(c, CHAT, u(img))["error"]["message"]
        assert c.post(CHAT, json={"messages": [{"role": "user", "content": "text still works"}]}).status_code == 200


def test_aspect_ratio_and_source_size_400(mk):
    with TestClient(mk()) as c:
        j = bad(c, CHAT, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(png(3000, 10, seed=1))}}]}]})
        assert "absolute aspect ratio must be smaller than 200" in j["error"]["message"]
    with TestClient(mk(max_source_pixels=100_000)) as c:
        j = bad(c, CHAT, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(png(400, 300))}}]}]})
        assert "120000 pixels) exceed the maximum of 100000 pixels" in j["error"]["message"]


def test_context_length_with_images(mk):
    A = png(1000, 1000, seed=40)                      # ~ 1000 tokens
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(A)}}]}]}
    with TestClient(mk(max_seq=800)) as c:
        j = bad(c, CHAT, body)
        assert j["error"]["code"] == "context_length_exceeded" and "images alone need" in j["error"]["message"]
        j = bad(c, MSGS, {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(A).decode()}}]}]})
        assert j["error"]["message"].startswith("prompt is too long: ") and j["error"]["message"].endswith(" tokens > 799 maximum")
    with TestClient(mk(max_tokens=500)) as c:
        assert "--image-max-tokens" in bad(c, CHAT, body)["error"]["message"]


def test_max_pixels_flag_lowers_the_image_budget(mk, q4m_dir):
    A = png(1000, 1000, seed=41)
    app = mk(max_pixels=1 << 18)
    with TestClient(app) as c:
        assert c.post(CHAT, json={"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(A)}}]}]}).status_code == 200
        gh, gw = last(app)[1]["images"][0][1:3]
        assert gh * gw * 256 <= 1 << 18
    full = proc(q4m_dir, A)
    assert full.grid_h * full.grid_w * 256 > 1 << 18


# ---- Anthropic
def b64src(data, mt="image/png"):
    return {"type": "base64", "media_type": mt, "data": base64.b64encode(data).decode()}


def test_anthropic_images_and_count_tokens(client, app, q4m_dir, q4_tpl):
    A, B = png(300, 200, seed=50), png(100, 150, seed=51)
    pa, pb = proc(q4m_dir, A), proc(q4m_dir, B)
    body = {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Compare"}, {"type": "image", "source": b64src(A)}, {"type": "text", "text": "with"},
        {"type": "image", "source": {"type": "url", "url": durl(B)}}, {"type": "text", "text": "please"}]}]}
    r = client.post(MSGS, json=body)
    assert r.status_code == 200, r.text
    s, kw = last(app)
    imgs = kw["images"]
    assert [i[3] for i in imgs] == [pa.key, pb.key]
    ref = [{"role": "user", "content": [{"type": "text", "text": "Compare"}, {"type": "image"}, {"type": "text", "text": "with"}, {"type": "image"},
                                        {"type": "text", "text": "please"}]}]
    want = expected_ids(q4_tpl, ref, [pa, pb])
    assert app.state.host.eng.last_prompt == want                       # no "\n\n" joiners around the images
    check_rows(want, imgs)
    assert r.json()["usage"]["input_tokens"] == len(want)
    c = client.post(MSGS + "/count_tokens", json={k: v_ for k, v_ in body.items() if k != "max_tokens"})
    assert c.status_code == 200 and c.json() == {"input_tokens": len(want)}


def test_anthropic_count_tokens_does_not_compute_pixels(client, app, q4m_dir, monkeypatch):
    seen = []
    orig = v.VisionService.process_bytes

    def spy(self, data, with_pixels=True):
        seen.append(with_pixels)
        return orig(self, data, with_pixels)

    monkeypatch.setattr(v.VisionService, "process_bytes", spy)
    A = png(300, 200, seed=52)
    body = {"messages": [{"role": "user", "content": [{"type": "image", "source": b64src(A)}]}]}
    r = client.post(MSGS + "/count_tokens", json=body)
    assert r.status_code == 200 and r.json()["input_tokens"] > 70 and seen == [False]
    n_sessions = len(app.state.host.eng.sessions)
    assert client.post(MSGS, json=dict(body, max_tokens=4, model="m")).status_code == 200
    assert seen == [False, True] and len(app.state.host.eng.sessions) == n_sessions + 1


def test_anthropic_tool_result_images_and_system(client, app, q4m_dir, q4_tpl):
    A, B = png(64, 64, seed=60), png(80, 48, seed=61)
    pa, pb = proc(q4m_dir, A), proc(q4m_dir, B)
    body = {"model": "m", "max_tokens": 8, "system": "Be brief.", "messages": [
        {"role": "user", "content": "look it up"},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t1", "name": "shot", "input": {"x": 1}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "text", "text": "screenshot:"}, {"type": "image", "source": b64src(A)}]},
            {"type": "text", "text": "and this one"}, {"type": "image", "source": b64src(B)}]}]}
    r = client.post(MSGS, json=body)
    assert r.status_code == 200, r.text
    imgs = last(app)[1]["images"]
    assert [i[3] for i in imgs] == [pa.key, pb.key]
    ref = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "look it up"},
           {"role": "assistant", "content": "ok", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "shot", "arguments": {"x": 1}}}]},
           {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "screenshot:"}, {"type": "image"}]},
           {"role": "user", "content": [{"type": "text", "text": "and this one"}, {"type": "image"}]}]
    assert app.state.host.eng.last_prompt == expected_ids(q4_tpl, ref, [pa, pb])
    body["messages"][2]["content"][0]["is_error"] = True
    assert client.post(MSGS, json=body).status_code == 200


def test_anthropic_text_with_images_in_separate_blocks_keeps_text(client, app, q4m_dir, q4_tpl):
    """Two text blocks around an image: the shared converter joins texts with \\n\\n; the joiners next to the image are taken off again, the others stay."""
    A = png(64, 64, seed=62)
    p = proc(q4m_dir, A)
    body = {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b\n\n"}, {"type": "image", "source": b64src(A)}, {"type": "text", "text": ""},
        {"type": "image", "source": b64src(A)}, {"type": "text", "text": "\n\nc"}, {"type": "text", "text": "d"}]}]}
    assert client.post(MSGS, json=body).status_code == 200
    ref = [{"role": "user", "content": [{"type": "text", "text": "a\n\nb\n\n"}, {"type": "image"}, {"type": "image"}, {"type": "text", "text": "\n\nc\n\nd"}]}]
    assert app.state.host.eng.last_prompt == expected_ids(q4_tpl, ref, [p, p])


def test_anthropic_400s(mk):
    A = png(64, 64)
    img = {"type": "image", "source": b64src(A)}
    m = lambda role, *blocks: {"model": "m", "max_tokens": 5, "messages": [{"role": role, "content": list(blocks)}]}  # noqa: E731
    with TestClient(mk(max_count=1)) as c:
        def check(body, why, path=MSGS):
            j = bad(c, path, body)
            assert j["type"] == "error" and j["error"]["type"] == "invalid_request_error" and why in j["error"]["message"], j
        check(m("user", img, img), "at most 1 images")
        check(m("assistant", img), "only valid in user turns")
        check(dict(m("user", {"type": "text", "text": "x"}), system=[{"type": "text", "text": "s"}, img]), "system prompt")
        check(m("user", {"type": "image", "source": {"type": "file", "file_id": "f"}}), "source type 'file'")
        check(m("user", {"type": "image"}), "source object")
        check(m("user", {"type": "image", "source": {"type": "base64", "data": 5}}), "string media_type and data")
        check(m("user", {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}), "--image-fetch")
        check(m("user", {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "!!!"}}), "not valid base64")
        check(m("user", {"type": "image", "source": b64src(b"not an image")}), "Failed to load image")
        check(m("user", {"type": "document", "source": {}}), "document input is not supported")
        check(m("user", {"type": "video"}), "video input is not supported")
        check(m("user", img, {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "video"}]}), "video input")


def test_anthropic_text_request_is_unchanged(client, app, q4_tpl):
    body = {"model": "m", "max_tokens": 8, "system": "Be brief.", "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": "there"}]}]}
    assert client.post(MSGS, json=body).status_code == 200
    assert "images" not in last(app)[1]
    assert app.state.host.eng.last_prompt == q4_tpl.prompt_ids([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi\n\nthere"}])
    c = client.post(MSGS + "/count_tokens", json={k: x for k, x in body.items() if k != "max_tokens"})
    assert c.json() == {"input_tokens": len(app.state.host.eng.last_prompt)}


# ---- Responses
def test_responses_input_image(client, app, q4m_dir, q4_tpl):
    A = png(300, 200, seed=70)
    p = proc(q4m_dir, A)
    body = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "what is this?"},
                                                   {"type": "input_image", "image_url": durl(A), "detail": "low"}]}], "instructions": "Be brief."}
    r = client.post(RESP, json=body)
    assert r.status_code == 200, r.text
    imgs = last(app)[1]["images"]
    assert len(imgs) == 1 and imgs[0][3] == p.key
    ref = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image"}]}]
    assert app.state.host.eng.last_prompt == expected_ids(q4_tpl, ref, [p])
    assert r.json()["usage"]["input_tokens"] == len(app.state.host.eng.last_prompt)
    body["input"][0]["content"][1]["image_url"] = {"url": durl(A)}
    assert client.post(RESP, json=body).status_code == 200


def test_responses_400s(client):
    A = png(32, 32)
    img = {"type": "input_image", "image_url": durl(A)}
    for content, role, why in [([img, {"type": "input_video"}], "user", "video input"), ([{"type": "input_file", "file_id": "f"}], "user", "input_file input"),
                               ([img], "assistant", "only supported in user"), ([{"type": "input_image", "file_id": "f"}], "user", "file_id is not supported"),
                               ([{"type": "input_image", "image_url": "https://example.com/a.png"}], "user", "--image-fetch"),
                               ([{"type": "image_url", "image_url": {"url": durl(A)}}], "user", "use input_image")]:
        j = bad(client, RESP, {"input": [{"role": role, "content": content}]})
        assert why in j["error"]["message"] and j["error"]["type"] == "invalid_request_error", (why, j)


# ---- the other model, and the hand-off contract
def test_a_host_without_the_q4m_hooks_refuses_images_as_before(q4m_dir, q4_tok, q4_tpl):
    """The other model's host (and the plain FakeHost of the older tests) has no `vision` attribute: an image part is the 400 it always was."""
    cfg = parse_args(["--model", q4m_dir, "--fake", "--max-seq", "4096"])
    host = FakeHost(cfg, q4_tpl, Q4mFakeEngine([1, 2, 3]))
    assert not hasattr(host, "vision") and not hasattr(host, "admission")
    app = build_app(cfg, host=host, tok=q4_tok, template=q4_tpl)
    with TestClient(app) as c:
        j = bad(c, CHAT, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})
        assert j["error"]["message"] == "text-only model: image, audio and document inputs are not supported"
        j = bad(c, MSGS, {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]})
        assert j["error"]["message"] == "text-only model: image and document blocks are not supported"
        j = bad(c, RESP, {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]})
        assert "unsupported content part type 'input_image'" in j["error"]["message"]
        assert c.post(CHAT, json={"messages": [{"role": "user", "content": "text"}]}).status_code == 200
        assert "images" not in host.eng.sessions[-1].kwargs
    # a plain list of ids carries no images: Gen asks the engine exactly as before
    from server.gen import Gen
    g = Gen(host, q4_tok, [1, 2, 3], 4, [], [], {}, None)
    assert g.images is None


def test_check_images_contract():
    px = np.zeros((16 * 16, 1536), np.float32)
    prompt = [1, VS] + [PAD] * 64 + [VE, 2]
    good = [(2, 16, 16, 123, px)]
    check_images(prompt, good)
    check_images(prompt, [])
    bads = [([(2, 16, 16, 123, px.astype(np.float64))], "float32"), ([(2, 16, 16, 123, np.asfortranarray(px))], "C-contiguous"),
            ([(2, 16, 16, 2 ** 64, px)], "key"), ([(2, 16, 16, -1, px)], "key"), ([(3, 16, 16, 1, px)], "does not carry"),
            ([(1, 16, 16, 1, px)], "does not carry"), ([(2, 15, 16, 1, px)], "even"), ([(2, 16, 16, 1, px[:-1])], "shape"),
            ([(60, 16, 16, 1, px)], "leave the prompt"), ([(2, 16, 16, 1, px), (10, 16, 16, 1, px)], "overlap"), ([(2, 16, 16, 1)], r"must be \(offset"),
            ([(2.0, 16, 16, 1, px)], "offset must be an int"), ([(2, 16, 16, True, px)], "key must be an int")]
    for imgs, why in bads:
        with pytest.raises(RuntimeError, match=why):
            check_images(prompt, imgs)
    e = Q4mFakeEngine([1, 2])
    s = e.start(np.asarray(prompt, np.int32), 4, [], images=good)
    assert e.last_images is good and s.images is good and s.kwargs["images"] is good
    with pytest.raises(RuntimeError, match="logprobs are not supported with images"):
        e.start(np.asarray(prompt, np.int32), 4, [], images=good, logprobs=0)
    with pytest.raises(RuntimeError, match="leave the prompt"):
        e.start(np.asarray([1, 2, 3], np.int32), 4, [], images=good)


def test_real_host_start_passes_images_only_when_given(monkeypatch, tmp_path):
    import sys
    import types

    import test_ngram_flags as ng
    import test_q4m_dispatch as d
    from server import model_select
    calls = []

    class Eng(d._Q4mStubEngine):
        def start(self, *a, **k):
            calls.append((a, k))
            return ng._Sess()

    mod = types.ModuleType("_dgxi_q4m")
    mod.RECOMMENDED_OPTS = {}
    mod.ServeEngine = types.SimpleNamespace(load=staticmethod(lambda model, opts: Eng(dict(opts), {"mode": 0})))
    monkeypatch.setitem(sys.modules, "_dgxi_q4m", mod)
    q = d.mkdir(tmp_path, "qwen4_moe", "q")
    h = model_select.make_engine_host(parse_args(["--model", q, "--max-seq", "4096"]), None)
    ng._wait_ready(h)
    assert h.vision is not None and h.vision.svc.error and "no preprocessor_config.json" in h.vision.svc.error  # no processor file: images off, text fine
    prompt = [1, VS] + [PAD] * 64 + [VE, 2]
    px = np.zeros((256, 1536), np.float32)
    h.start(prompt, 4, [248046], {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
                                  "frequency_penalty": 0.0, "seed": 0}, snap_at=[64])
    assert "images" not in calls[-1][1] and set(calls[-1][1]) >= {"spec", "spec_k", "use_cache", "snap_at", "temperature"}
    sp = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 0}
    h.start(prompt, 4, [248046], sp, images=[(2, 16, 16, 7, px)])
    a, k = calls[-1]
    assert k["images"] == [(2, 16, 16, 7, px)] and k["images"][0][4] is px and a[0].dtype == np.int32 and a[0].tolist() == prompt
    with pytest.raises(RuntimeError, match="logprobs are not supported with images"):
        h.start(prompt, 4, [248046], sp, logprobs=0, images=[(2, 16, 16, 7, px)])
    with pytest.raises(RuntimeError, match="leave the prompt"):
        h.start([1, 2, 3], 4, [248046], sp, images=[(2, 16, 16, 7, px)])
    with pytest.raises(RuntimeError, match="does not carry"):
        h.start([1, 2] + [3] * 64 + [4, 5], 4, [248046], sp, images=[(2, 16, 16, 7, px)])
    h.shutdown()
