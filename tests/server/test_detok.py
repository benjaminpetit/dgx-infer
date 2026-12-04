import random

from server.tokenizer import IncrementalDetokenizer

TEXTS = ["Hello, world! The quick brown fox.", "日本語のテキストと中文混合。", "emoji 🎉🚀👍🏽 and flags 🇩🇪🇯🇵",
         "def f(x):\n    return x ** 2  # ünïcödé", "Ελληνικά, русский, العربية, हिन्दी", "  leading spaces\n\n\ttabs"]


def test_detok_random_streams(tok):
    rng = random.Random(7)
    for trial in range(200):
        text = "".join(rng.choice(TEXTS) for _ in range(rng.randint(1, 4)))
        ids = tok.encode(text)
        # random id streams too (arbitrary byte tokens can split UTF-8 sequences)
        if trial % 3 == 0:
            ids = ids + [rng.randrange(0, 150000) for _ in range(rng.randint(1, 20))]
        d = IncrementalDetokenizer(tok)
        out, i = [], 0
        while i < len(ids):
            n = rng.randint(1, 5)
            out.append(d.push(ids[i:i + n]))
            i += n
        out.append(d.flush())
        assert "".join(out) == tok.decode(ids), (trial, ids)
