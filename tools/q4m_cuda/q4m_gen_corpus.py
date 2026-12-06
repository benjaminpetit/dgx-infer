#!/usr/bin/env python3
"""Speed hunt: a small corpus of the model's own output for tools/q4m_cuda/q4m_draft_order.py (--ids-json): general chat / prose / reasoning prompts that are
NOT the bench prompts (q4m_spec_bench.py, conc_bench), generated with the speculative decode (greedy, auto-K), thinking on for every third prompt.
The technical corpora of q4m_draft_order.py cover code and documentation; this adds the tokens of ordinary answers.
usage (GPU window): python3 tools/q4m_cuda/q4m_gen_corpus.py --model /model --n 384 --out build/q4m/fast/gen_corpus.json"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
STOP = [248046, 248044]

PROMPTS = [
    "What are the main causes of the First World War? Give a short overview.",
    "Write a polite email to my landlord asking to fix a leaking kitchen tap.",
    "Explain the difference between a virus and a bacterium to a ten year old.",
    "Give me a three day itinerary for a first visit to Lisbon.",
    "What is the difference between affect and effect? Include examples.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "How do I prepare for a job interview as a junior accountant?",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "A train leaves at 9:15 and travels 240 km at 80 km/h. When does it arrive? Explain your steps.",
    "What should I consider when adopting a rescue dog?",
    "Explain how compound interest works, with a worked example.",
    "Write a poem about the first snow of winter.",
    "Compare electric cars and hybrid cars: advantages and disadvantages.",
    "How does the human immune system respond to a vaccine?",
    "Give me a recipe for a vegetarian lasagna, with quantities for four people.",
    "What were the consequences of the invention of the printing press?",
    "I feel overwhelmed at work. What are some practical ways to manage stress?",
    "Explain what inflation is and why central banks raise interest rates.",
    "Translate into French, German and Spanish: 'Where is the nearest train station, please?'",
    "Describe the water cycle and why it matters for agriculture.",
    "Write a product description for a reusable stainless steel water bottle.",
    "What is the theory of plate tectonics? Mention the evidence for it.",
    "Give feedback on this sentence and rewrite it: 'Me and him goes to the store yesterday for buy milk.'",
    "How do airplanes stay in the air? Keep it simple but accurate.",
    "Plan a weekly study schedule for a student preparing for final exams in maths, history and biology.",
    "What are the arguments for and against a four day working week?",
    "Explain the rules of chess to a complete beginner.",
    "Write a short speech for my sister's wedding. She loves hiking and terrible puns.",
    "If I have 3 red, 4 blue and 5 green marbles and draw two without replacement, what is the probability both are blue?",
    "What is the difference between weather and climate?",
    "Describe the main features of Gothic architecture.",
    "How do I change a flat bicycle tyre? List the steps.",
    "Write a SQL query that returns the ten customers with the highest total order value, and explain it.",
    "Write a Python function that merges two sorted lists, with a docstring and a short test.",
    "Explain what a REST API is and how it differs from GraphQL.",
    "Write a bash script that renames every .jpeg file in a directory to .jpg and prints a summary.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Give me five ideas for a birthday present for a colleague who likes gardening.",
    "Explain the Pythagorean theorem and prove it in a simple way.",
    "Write a cover letter opening paragraph for a nurse applying to a children's hospital.",
    "What happened during the fall of the Berlin Wall?",
    "How do vaccines get approved? Describe the phases of clinical trials.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _dgxi_q4m as q
    from server.model_select import make_tok, make_template
    tok = make_tok(a.model)
    tpl = make_template(a.model, tok)
    eng = q.Engine(a.model, max_seq=4096, arena_mib=6144)
    if os.environ.get("DGXI_DV_ORDER"):
        eng.set_draft_order(os.environ["DGXI_DV_ORDER"])
    out = []
    t0 = time.time()
    for i, text in enumerate(PROMPTS):
        kw = {} if i % 3 == 0 else {"enable_thinking": False}
        ids = [int(x) for x in tpl.prompt_ids([{"role": "user", "content": text}], **kw)]
        gen = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), 0, 0.0, True, True, a.n, STOP, 1024)]
        out.append(gen)
        json.dump(dict(prompts=PROMPTS[:i + 1], gen=out), open(a.out, "w"))
    print(f"{len(out)} prompts, {sum(len(g) for g in out)} tokens, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
