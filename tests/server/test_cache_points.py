"""7.3.5: snapshot points from the prompt ids (b_sys / b_hist, floor 64) and their prefix stability."""
from server.gen import snap_points

SYS = "You are a careful assistant. " * 60
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather " * 20,
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def _check(template, tok, messages, tools=None):
    ids = template.prompt_ids(messages, tools)
    im = tok.token_to_id("<|im_start|>")
    pts = getattr(tok, "snap_points", snap_points)(ids, im)  # what Gen uses (qwen4_moe: Tok4.snap_points)
    starts = [i for i, t in enumerate(ids) if t == im]
    assert all(p % 64 == 0 and 256 <= p < len(ids) for p in pts)
    # b_hist == the history rendered alone (no generation prompt): the ids agree on the prefix
    hist = template.prompt_ids(messages, tools, add_generation_prompt=False)
    assert starts[-1] == len(hist) and ids[:len(hist)] == hist
    if len(starts) >= 2:  # b_sys: the first block encoded alone (the template refuses a system-only render)
        text = template.render(messages, tools)
        cut = text.index("<|im_start|>", 1)
        alone = tok.encode(text[:cut])
        assert ids[:len(alone)] == alone and starts[1] == len(alone)
    return ids, pts


def test_points_system_and_history(template, tok):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": "Hello there. " * 50}]
    ids, pts = _check(template, tok, msgs, TOOLS)
    assert len(pts) == 2
    # turn 2 extends the snapshot prefixes of turn 1
    msgs2 = msgs + [{"role": "assistant", "content": "Hi! How can I help?"}, {"role": "user", "content": "Weather?"}]
    ids2, _ = _check(template, tok, msgs2, TOOLS)
    for p in pts:
        assert ids2[:p] == ids[:p]


def test_points_short_prompt(template, tok):
    ids, pts = _check(template, tok, [{"role": "user", "content": "Hi"}])
    assert pts == []


def test_cache_budget_default():
    """8.6: --cache-gib defaults to 3 GiB up to max_seq 16384, 2 GiB up to 131072 and (8.9a) CACHE_GIB_256K above;
    an explicit value wins."""
    from server.config import CACHE_GIB_256K, default_cache_gib, parse_args
    assert default_cache_gib(16384) == 3.0 and default_cache_gib(131072) == 2.0
    assert default_cache_gib(262144, 1) == CACHE_GIB_256K
    assert parse_args(["--model", "/nonexistent"]).cache_gib == 2.0  # H1 deployment: the default max_seq is 131072
    assert parse_args(["--model", "/nonexistent", "--max-seq", "262144"]).cache_gib == CACHE_GIB_256K
    assert parse_args(["--model", "/nonexistent", "--max-seq", "131072"]).cache_gib == 2.0
    assert parse_args(["--model", "/nonexistent", "--max-seq", "16384"]).cache_gib == 3.0
    assert parse_args(["--model", "/nonexistent", "--cache-gib", "1.5"]).cache_gib == 1.5
