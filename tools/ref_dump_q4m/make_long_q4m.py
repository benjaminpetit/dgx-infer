#!/usr/bin/env python3
"""Q4: long-context prompts for qwen4_moe (qwen4 tokenizer + chat template of the checkpoint). Same recipe as tools/eval/noise_band/make_long.py
(real Python stdlib source of the container, truncated at an exact token count, a question after the documents, thinking off) with the
Qwen4 tokenizer. Runs inside the qwen4 vLLM image, tokenizer only (no GPU needed). Writes <out>/<name>/tokens.json {name, files, stdlib, input_ids}.
  docker run --rm --entrypoint python3 -v $HOME/models/qwen4-35b-a3b-nvfp4-lil:/model:ro -v $PWD:/src IMAGE /src/tools/ref_dump_q4m/make_long_q4m.py --out /src/goldens/q4m/long"""
import argparse
import json
import os
import sysconfig

from transformers import AutoTokenizer

SETS = {
    "l2k": (2048, ["bisect.py", "heapq.py"]),
    "l8k": (8192, ["bisect.py", "heapq.py", "textwrap.py", "fractions.py", "string.py", "shlex.py", "colorsys.py"]),
    "l16k": (16384, ["argparse.py", "statistics.py", "configparser.py", "difflib.py", "ast.py", "typing.py"]),
    "l32k": (32768, ["uuid.py", "codecs.py", "xmlrpc/server.py", "ntpath.py", "json/decoder.py", "cgi.py", "xml/dom/expatbuilder.py"]),
    "l64k": (65536, ["os.py", "multiprocessing/connection.py", "socket.py", "re/_parser.py", "ftplib.py", "random.py", "sysconfig.py",
                     "tabnanny.py", "aifc.py", "tempfile.py", "functools.py", "logging/config.py"]),
    "l128k": (131072 - 64, ["logging/handlers.py", "imaplib.py", "optparse.py", "http/client.py", "importlib/_bootstrap.py", "collections/__init__.py",
                            "xmlrpc/client.py", "ssl.py", "pathlib.py", "asyncio/unix_events.py", "runpy.py", "urllib/parse.py",
                            "multiprocessing/managers.py", "http/server.py", "platform.py", "email/message.py", "asyncio/selector_events.py"]),
    # TC1 (docs/qwen4_tc_stage1_plan.md): the 24K-128K long band of phase 8.5 (l32k / l64k / l128k above, plus these, disjoint file sets)
    "l24k": (24000, ["calendar.py", "gettext.py", "zipapp.py", "netrc.py", "fileinput.py", "sched.py", "graphlib.py", "contextlib.py", "copy.py"]),
    "l48k": (48000, ["smtplib.py", "poplib.py", "mimetypes.py", "webbrowser.py", "trace.py", "profile.py", "pstats.py", "cProfile.py", "timeit.py",
                     "selectors.py", "queue.py", "weakref.py", "numbers.py"]),
    "l96k": (96000, ["concurrent/futures/process.py", "concurrent/futures/thread.py", "concurrent/futures/_base.py", "asyncio/tasks.py", "asyncio/streams.py",
                     "asyncio/events.py", "email/utils.py", "email/feedparser.py", "html/parser.py", "http/cookiejar.py", "http/cookies.py", "unittest/case.py",
                     "unittest/mock.py", "csv.py", "hashlib.py", "hmac.py", "base64.py", "quopri.py", "wave.py", "token.py", "tokenize.py", "codeop.py",
                     "code.py", "dis.py", "opcode.py"]),
}
USED = set()
FILL = ["pydoc.py", "_pydatetime.py", "doctest.py", "pickletools.py", "locale.py", "turtle.py", "_pyio.py", "inspect.py", "tarfile.py",
        "subprocess.py", "threading.py", "shutil.py", "typing.py", "ipaddress.py", "enum.py", "pickle.py", "pdb.py", "dataclasses.py",
        "argparse.py", "statistics.py", "configparser.py", "difflib.py", "ast.py", "zipfile/__init__.py", "mailbox.py", "decimal.py",
        "email/_header_value_parser.py", "urllib/request.py", "xml/etree/ElementTree.py", "asyncio/base_events.py", "xml/dom/minidom.py"]
QUESTION = "\n\nThe files above are Python standard library source code. Briefly describe what the first module in this listing is used for."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    std = sysconfig.get_paths()["stdlib"]
    marker = "\u0001BODY\u0001"
    chat = tok.apply_chat_template([{"role": "user", "content": marker + QUESTION}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre_t, post_t = chat.split(marker)
    pre, post = tok.encode(pre_t, add_special_tokens=False), tok.encode(post_t, add_special_tokens=False)
    for name, (total, files) in SETS.items():
        if a.only and name not in a.only.split(","):
            continue
        n = total - len(pre) - len(post)
        files = [f for f in files if os.path.exists(os.path.join(std, f))]  # python 3.14 in the qwen4 image: some modules moved
        text = ""
        for f in files + [g for g in FILL if g not in files and g not in USED]:
            text += f"### File: {f}\n" + open(os.path.join(std, f), encoding="utf-8").read() + "\n\n"
            if len(text) > 6 * n:
                break
        body = tok.encode(text, add_special_tokens=False)
        assert len(body) >= n, (name, len(body), n)
        USED.update(files)
        ids = pre + body[:n] + post
        assert len(ids) == total
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        json.dump(dict(name=name, files=files, stdlib=std, input_ids=ids), open(os.path.join(a.out, name, "tokens.json"), "w"))
        print(name, len(ids), flush=True)


if __name__ == "__main__":
    main()
