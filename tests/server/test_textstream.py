from server.textstream import OutputPipeline


class CharTok:
    """One token per character (ids = code points), enough to test every cut position."""

    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


T = CharTok()
EOS = 0


def run(text, cuts, start_reasoning=True, stops=(), eos=True):
    p = OutputPipeline(T, start_reasoning, list(stops), [EOS])
    ids = T.encode(text) + ([EOS] if eos else [])
    ev = []
    prev = 0
    for c in list(cuts) + [len(ids)]:
        ev += p.feed(ids[prev:c])
        prev = c
    ev += p.finish("stop" if eos else "length")
    r = "".join(v for k, v in ev if k == "reasoning")
    c = "".join(v for k, v in ev if k == "content")
    return r, c, ev, p


def test_reasoning_split_every_cut():
    text = "Thinking hard.\n\n</think>\n\nThe answer is 4."
    for i in range(len(text) + 1):
        r, c, ev, p = run(text, [i])
        assert r == "Thinking hard." and c == "The answer is 4.", i
        assert ev[-1] == ("finish", "stop")
    r, c, _, _ = run(text, range(1, len(text)))  # one char per feed
    assert (r, c) == ("Thinking hard.", "The answer is 4.")


def test_leading_think_in_content_mode():
    text = "\n<think>\nplan\n</think>\n\nok"
    for i in range(len(text) + 1):
        r, c, _, _ = run(text, [i], start_reasoning=False)
        assert (r, c) == ("\nplan", "ok"), i
    r, c, _, _ = run("Hello <think> not a tag", [3], start_reasoning=False)
    assert (r, c) == ("", "Hello <think> not a tag")


def test_unfinished_reasoning_is_all_reasoning():
    r, c, ev, _ = run("still thinking </thi", [5], eos=False)
    assert c == "" and r == "still thinking </thi" and ev[-1] == ("finish", "length")


def test_stop_string_every_cut():
    text = "foo STOP bar"
    for i in range(len(text) + 1):
        for j in range(i, len(text) + 1):
            r, c, ev, p = run(text, [i, j], start_reasoning=False, stops=["STOP"], eos=False)
            assert c == "foo " and r == "", (i, j)
            assert ("stop_string", "STOP") in ev and ev[-1] == ("finish", "stop")
            assert p.completion_tokens == len("foo STOP")


def test_stop_string_in_reasoning():
    r, c, ev, p = run("abc XYZ def</think>\n\nhi", [2], stops=["XYZ"], eos=False)
    assert r == "abc " and c == "" and ev[-1] == ("finish", "stop") and p.completion_tokens == len("abc XYZ")


def test_stop_id_counts_and_not_detokenized():
    r, c, ev, p = run("a</think>\n\nb", [], eos=True)
    assert (r, c) == ("a", "b") and p.completion_tokens == len("a</think>\n\nb") + 1 and p.eos
    assert p.reasoning_tokens == len("a</think>")  # tokens fed while in reasoning mode (the tag included)


def test_partial_holdback_flushed_at_end():
    r, c, ev, _ = run("x</thi", [], start_reasoning=False, stops=["zzzz"], eos=False)
    assert c == "x</thi"


def test_raw_mode_no_split():
    r, c, _, _ = run("<think>a</think>b", [2], start_reasoning=None, eos=False)
    assert (r, c) == ("", "<think>a</think>b")
