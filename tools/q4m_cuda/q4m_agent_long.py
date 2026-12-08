#!/usr/bin/env python3
"""Long-context agent-turn bench for the sampled drafter decision (docs/qwen4_mtp_k.md section 5). HTTP client (OpenAI /v1/chat/completions, streaming) of a
server on --url; run it from the recipe bench directory (it imports `common.stream_chat` of ~/q4m-recipe-bench/bench).

Each prompt is Claude-Code-like: a long system prompt, 14 tool definitions (written for this bench, no private data), a user task, then an alternation of
assistant tool calls (Read / Grep / Glob / Bash) and tool results that contain real source files of this repository (served from --repo, `cat -n` style), and a
final user request for an agent turn. Sampled T 1.0, top_p 0.95, top_k 20, thinking on (reasoning_effort high), max_tokens --max-tokens. The prompts are
deterministic (seeded by prompt index), the length targets are spread over 20K - 60K tokens (chars / 3.3, the real count is the server's prompt_tokens).
Per request: decode tok/s as in the recipe (completion_tokens - 1) / (t_last - t_first), TTFT, prompt tokens, cached tokens, completion tokens.

usage: q4m_agent_long.py OUT.json --url http://127.0.0.1:8001 --repo /repo --reps 3 [--targets 20,25,...] [--max-tokens 700]"""
import argparse
import json
import os
import random
import statistics
import sys
import time

TOOLS = [
    ("Bash", "Executes a given bash command in a persistent shell session with an optional timeout, ensuring proper handling and security measures. Before executing "
     "the command, verify that the parent directory exists. Always quote file paths that contain spaces. Avoid using find, grep, cat, head, tail, sed, awk or echo "
     "unless explicitly instructed: use the dedicated tools instead. When issuing multiple commands, use ';' or '&&' to separate them. Try to maintain the working "
     "directory by using absolute paths. The output is truncated when it exceeds 30000 characters.",
     {"command": ("string", "The command to execute"), "timeout": ("integer", "Optional timeout in milliseconds (max 600000)"),
      "description": ("string", "Clear, concise description of what this command does in 5-10 words")}, ["command"]),
    ("Read", "Reads a file from the local filesystem. You can access any file directly by using this tool. The file_path parameter must be an absolute path, not a "
     "relative path. By default it reads up to 2000 lines starting from the beginning of the file. You can optionally specify a line offset and limit, which is "
     "handy for long files. Any lines longer than 2000 characters will be truncated. Results are returned using cat -n format, with line numbers starting at 1. "
     "This tool can read images and PDF files, and Jupyter notebooks. You can call multiple tools in a single response.",
     {"file_path": ("string", "The absolute path to the file to read"), "offset": ("integer", "The line number to start reading from"),
      "limit": ("integer", "The number of lines to read")}, ["file_path"]),
    ("Edit", "Performs exact string replacements in files. You must use the Read tool at least once in the conversation before editing. When editing text from Read "
     "tool output, ensure you preserve the exact indentation as it appears AFTER the line number prefix. ALWAYS prefer editing existing files in the codebase. The "
     "edit will FAIL if old_string is not unique in the file; provide a larger string with more surrounding context to make it unique or use replace_all to change "
     "every instance of old_string.",
     {"file_path": ("string", "The absolute path to the file to modify"), "old_string": ("string", "The text to replace"),
      "new_string": ("string", "The text to replace it with (must be different from old_string)"),
      "replace_all": ("boolean", "Replace all occurrences of old_string (default false)")}, ["file_path", "old_string", "new_string"]),
    ("Write", "Writes a file to the local filesystem. This tool will overwrite the existing file if there is one at the provided path. If this is an existing file, "
     "you MUST use the Read tool first to read the file's contents. ALWAYS prefer editing existing files in the codebase. NEVER write new files unless explicitly "
     "required. NEVER proactively create documentation files or README files.",
     {"file_path": ("string", "The absolute path to the file to write"), "content": ("string", "The content to write to the file")}, ["file_path", "content"]),
    ("Glob", "Fast file pattern matching tool that works with any codebase size. Supports glob patterns like \"**/*.js\" or \"src/**/*.ts\". Returns matching file "
     "paths sorted by modification time. Use this tool when you need to find files by name patterns. When you are doing an open ended search that may require "
     "multiple rounds of globbing and grepping, use the Task tool instead.",
     {"pattern": ("string", "The glob pattern to match files against"), "path": ("string", "The directory to search in; omit for the current directory")}, ["pattern"]),
    ("Grep", "A powerful search tool built on ripgrep. ALWAYS use Grep for search tasks. NEVER invoke grep or rg as a Bash command. Supports full regex syntax. "
     "Filter files with the glob parameter or the type parameter. Output modes: \"content\" shows matching lines, \"files_with_matches\" shows only file paths "
     "(default), \"count\" shows match counts. Use Task tool for open-ended searches requiring multiple rounds. Pattern syntax: uses ripgrep, so literal braces "
     "need escaping. Multiline matching: by default patterns match within single lines only.",
     {"pattern": ("string", "The regular expression pattern to search for in file contents"), "path": ("string", "File or directory to search in"),
      "glob": ("string", "Glob pattern to filter files"), "output_mode": ("string", "content, files_with_matches or count"),
      "-i": ("boolean", "Case insensitive search"), "-n": ("boolean", "Show line numbers"), "head_limit": ("integer", "Limit output to the first N entries")},
     ["pattern"]),
    ("TodoWrite", "Use this tool to create and manage a structured task list for your current coding session. This helps you track progress, organize complex tasks, "
     "and demonstrate thoroughness to the user. Use it proactively for complex multi-step tasks (3 or more distinct steps), when the user provides multiple tasks, "
     "and after receiving new instructions. Mark tasks as in_progress BEFORE beginning work; exactly one task should be in_progress at any time. Mark tasks "
     "completed IMMEDIATELY after finishing. Do not use it for a single trivial task.",
     {"todos": ("array", "The updated todo list, each item with content, status (pending, in_progress, completed) and activeForm")}, ["todos"]),
    ("Task", "Launch a new agent to handle complex, multi-step tasks autonomously. Available agent types: general-purpose (research, search and multi-step "
     "execution), Explore (fast read-only codebase exploration), Plan (software architect agent for implementation plans). When NOT to use: if you want to read a "
     "specific file path, use Read or Glob instead; if you are searching for a specific class definition, use Glob; if you are searching code within 2-3 files, "
     "use Read. Launch multiple agents concurrently whenever possible. The agent's outputs should generally be trusted.",
     {"description": ("string", "A short (3-5 word) description of the task"), "prompt": ("string", "The task for the agent to perform"),
      "subagent_type": ("string", "The type of specialized agent to use for this task")}, ["description", "prompt", "subagent_type"]),
    ("WebFetch", "Fetches content from a specified URL and processes it using an AI model. Takes a URL and a prompt as input, fetches the URL content, converts "
     "HTML to markdown and processes the content with the prompt. The URL must be a fully-formed valid URL. HTTP URLs are automatically upgraded to HTTPS. This "
     "tool is read-only and does not modify any files. Results may be summarized if the content is very large. Includes a self-cleaning 15-minute cache.",
     {"url": ("string", "The URL to fetch content from"), "prompt": ("string", "The prompt to run on the fetched content")}, ["url", "prompt"]),
    ("WebSearch", "Allows searching the web and using the results to inform responses. Provides up-to-date information for current events and recent data. Returns "
     "search result information formatted as search result blocks. Domain filtering is supported to include or block specific websites. Use this tool for "
     "accessing information beyond the knowledge cutoff.",
     {"query": ("string", "The search query to use"), "allowed_domains": ("array", "Only include results from these domains"),
      "blocked_domains": ("array", "Never include results from these domains")}, ["query"]),
    ("NotebookEdit", "Completely replaces the contents of a specific cell in a Jupyter notebook (.ipynb file) with new source. Jupyter notebooks are interactive "
     "documents that combine code, text, and visualizations. The notebook_path parameter must be an absolute path. The cell_number is 0-indexed. Use edit_mode "
     "insert to add a new cell at the index specified by cell_number; use delete to delete the cell.",
     {"notebook_path": ("string", "The absolute path to the Jupyter notebook file"), "cell_number": ("integer", "The index of the cell to edit (0-based)"),
      "new_source": ("string", "The new source for the cell"), "cell_type": ("string", "code or markdown"), "edit_mode": ("string", "replace, insert or delete")},
     ["notebook_path", "new_source"]),
    ("BashOutput", "Retrieves output from a running or completed background bash shell. Takes a shell_id parameter identifying the shell. Always returns only new "
     "output since the last check. Returns stdout and stderr output along with shell status. Supports optional regex filtering to show only lines matching a "
     "specific pattern. Use this tool when you need to monitor or check the output of a long-running shell.",
     {"bash_id": ("string", "The ID of the background shell to retrieve output from"), "filter": ("string", "Optional regular expression to filter the output lines")},
     ["bash_id"]),
    ("KillShell", "Kills a running background bash shell by its ID. Takes a shell_id parameter identifying the shell to kill. Returns a success or failure status. "
     "Use this tool when you need to terminate a long-running shell. Shell IDs can be found using the /bashes command.",
     {"shell_id": ("string", "The ID of the background shell to kill")}, ["shell_id"]),
    ("ExitPlanMode", "Use this tool when you are in plan mode and have finished presenting your plan and are ready to code. This will prompt the user to exit plan "
     "mode. IMPORTANT: only use this tool when the task you are planning requires planning the implementation steps of a task that requires writing code. For "
     "research tasks where you are gathering information, searching files, reading files or in general trying to understand the codebase, do NOT use this tool.",
     {"plan": ("string", "The plan you came up with, that you want the user to approve. Supports markdown. The plan should be pretty concise.")}, ["plan"]),
]

SYSTEM = """You are an interactive CLI tool that helps users with software engineering tasks. Use the instructions below and the tools available to you to assist the user.

# Tone and style
You should be concise, direct, and to the point. Your output will be displayed on a command line interface; use GitHub-flavored markdown, rendered in a monospace font. Output text to communicate with the user; all text you output outside of tool use is displayed to the user. Only use tools to complete tasks, never use tools such as Bash or code comments as means to communicate with the user during the session. Only use emojis if the user explicitly requests it. Avoid answering with unnecessary preamble or postamble, such as explaining your code or summarizing your action, unless the user asks you to.

# Professional objectivity
Prioritize technical accuracy and truthfulness over validating the user's beliefs. Focus on facts and problem-solving, providing direct, objective technical info without any unnecessary superlatives, praise, or emotional validation. Apply the same rigorous standards to all ideas and disagree when necessary, even if it may not be what the user wants to hear. When there is uncertainty, investigate to find the truth first rather than instinctively confirming the user's beliefs.

# Task management
You have access to the TodoWrite tool to help you manage and plan tasks. Use this tool very frequently to ensure that you are tracking your tasks and giving the user visibility into your progress. It is also helpful for planning tasks and for breaking down larger complex tasks into smaller steps. If you do not use this tool when planning, you may forget to do important tasks, which is unacceptable. It is critical that you mark todos as completed as soon as you are done with a task. Do not batch up multiple tasks before marking them as completed.

# Doing tasks
The user will primarily request you perform software engineering tasks. This includes solving bugs, adding new functionality, refactoring code, explaining code, and more. For these tasks the following steps are recommended:
- Use the TodoWrite tool to plan the task if required.
- Use the available search tools to understand the codebase and the user's query. You are encouraged to use the search tools extensively both in parallel and sequentially.
- Implement the solution using all tools available to you.
- Verify the solution if possible with tests. NEVER assume a specific test framework or test script. Check the README or search the codebase to determine the testing approach.
- VERY IMPORTANT: When you have completed a task, you MUST run the lint and typecheck commands if they were provided to you to ensure your code is correct.
NEVER commit changes unless the user explicitly asks you to. It is VERY IMPORTANT to only commit when explicitly asked, otherwise the user will feel that you are being too proactive.

# Tool usage policy
- When doing file search, prefer to use the Task tool in order to reduce context usage.
- You have the capability to call multiple tools in a single response. When multiple independent pieces of information are requested, batch your tool calls together for optimal performance.
- If the user specifies that they want you to run tools "in parallel", you MUST send a single message with multiple tool use content blocks.
- Use specialized tools instead of bash commands when possible, as this provides a better user experience. Reserve bash tools exclusively for actual system commands and terminal operations that require shell execution.

# Code references
When referencing specific functions or pieces of code include the pattern `file_path:line_number` to allow the user to easily navigate to the source code location.

# Conventions
When making changes to files, first understand the file's code conventions. Mimic code style, use existing libraries and utilities, and follow existing patterns. NEVER assume that a given library is available, even if it is well known. Whenever you write code that uses a library or framework, first check that this codebase already uses the given library. When you create a new component, first look at existing components to see how they are written. When you edit a piece of code, first look at the code's surrounding context (especially its imports) to understand the code's choice of frameworks and libraries. Always follow security best practices. Never introduce code that exposes or logs secrets and keys. Never commit secrets or keys to the repository. IMPORTANT: DO NOT ADD ***ANY*** COMMENTS unless asked.

Here is useful information about the environment you are running in:
<env>
Working directory: /work/dgx-infer
Is directory a git repository: Yes
Platform: linux
OS Version: Linux 6.11
Today's date: 2026-12-08
</env>
"""

TASKS = [
    "The speculative decoding cycle picks its draft length K from a cost model. Read the relevant code and explain, with file and line references, what could go wrong if the constants in the cost model are stale, then propose a concrete, minimal patch.",
    "I want to understand how the server turns an HTTP request into engine calls and where time could be lost between the request arriving and the first token. Walk through the code you have read and list the three most likely sources of latency.",
    "Review the code you have read for correctness risks in concurrency handling (locks, queues, shared state). Give me a prioritized list with the exact functions involved and how each could be tested.",
    "Find out how the prefix cache decides what to evict, from the files you have read, and tell me whether a long system prompt with tool definitions would be protected. Propose the smallest change that protects it.",
    "Summarize the design of the batched verify path, list its invariants, and describe a test that would catch a violation of each invariant.",
    "Explain what happens to a request whose context is longer than the free KV space, according to the code you have read, and write the patch that makes the error message more actionable.",
    "Look at the results documents and the code you have read and tell me which measured number in the docs is least supported by the code path, and how to re-measure it.",
    "Write a short design for adding a per-request option that selects the drafter, using the structures you have read. Name every file that needs to change.",
    "Compare the sampled and the greedy paths in the code you have read and list every place where the two diverge, then say which divergence is the riskiest for exactness.",
    "Plan a refactor that removes duplicated launch code between the single-sequence and the batched paths, step by step, without changing numerics.",
]
FOLLOW = ("Now give me your analysis. Think it through, then, if it helps, use a tool to verify one specific claim before answering. "
          "Keep the final answer under 400 words.")


def pick_files(repo, rng):
    cands = []
    for sub in ("csrc/engine_q4m", "server", "docs", "tools/q4m_cuda", "tools/q4m_dflash"):
        d = os.path.join(repo, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if os.path.isfile(p) and fn.endswith((".py", ".cpp", ".hpp", ".cu", ".md", ".sh")) and 2000 < os.path.getsize(p) < 140000:
                cands.append(os.path.join(sub, fn))
    rng.shuffle(cands)
    return cands


def build(repo, idx, target_tokens, ratio=3.3):
    rng = random.Random(7000 + idx)
    tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
        "type": "object", "properties": {k: ({"type": t, "description": ds} if t != "array" else {"type": "array", "items": {"type": "string"}, "description": ds})
                                         for k, (t, ds) in props.items()}, "required": req}}} for n, d, props, req in TOOLS]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASKS[idx % len(TASKS)]}]
    budget = int(target_tokens * ratio) - len(SYSTEM) - sum(len(json.dumps(t)) for t in tools) - 1500
    used, files = 0, pick_files(repo, rng)
    n = 0
    for rel in files:
        if used >= budget:
            break
        txt = open(os.path.join(repo, rel), errors="replace").read()
        room = budget - used
        if len(txt) > room:
            txt = txt[:max(room, 3000)]
        body = "\n".join(f"{i + 1:6d}\t{ln}" for i, ln in enumerate(txt.split("\n")))
        cid = f"call_{idx}_{n}"
        name, args = ("Read", {"file_path": f"/work/dgx-infer/{rel}"}) if n % 5 else ("Grep", {"pattern": "spec_cycle|K_next|kPrior", "path": f"/work/dgx-infer/{os.path.dirname(rel)}"})
        if name == "Grep":
            body = body[:2000] + "\n... (output truncated)"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": body})
        used += len(body) + 200
        n += 1
    msgs.append({"role": "user", "content": FOLLOW})
    return msgs, tools


def flatten(msgs):
    out = []
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            c = m["tool_calls"][0]["function"]
            out.append({"role": "assistant", "content": f"I will call {c['name']} with {c['arguments']}"})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": "Tool output:\n" + m["content"]})
        else:
            out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--repo", default="/repo")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--targets", default="20,24,28,32,36,40,45,50,55,60")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--salt", default="a")
    ap.add_argument("--dump", default="")
    ap.add_argument("--notools", action="store_true", help="same prompts without the tools parameter: tool calls and results flattened into plain assistant / user text")
    a = ap.parse_args()
    from common import stream_chat
    targets = [int(x) * 1000 for x in a.targets.split(",")]
    built = [build(a.repo, i, t) for i, t in enumerate(targets)]
    if a.dump:
        json.dump([dict(messages=m, tools=t) for m, t in built], open(a.dump, "w"))
    stream_chat(a.url, a.model, [{"role": "user", "content": "Say ok."}], max_tokens=16, temperature=0, enable_thinking=False)
    res = []
    for rep in range(a.reps):
        for i, (m, t) in enumerate(built):
            m0 = [dict(m[0], content=f"[{a.salt}] " + m[0]["content"])] + m[1:]  # same salt in both windows of a pair: the same prompts
            if a.notools:
                m0 = flatten(m0)
            r = stream_chat(a.url, a.model, m0, max_tokens=a.max_tokens, temperature=1.0, top_p=0.95, top_k=20, seed=5000 + rep * 100 + i, tools=None if a.notools else t,
                            tool_choice=None if a.notools else "auto", reasoning_effort="high")
            row = dict(prompt=i, target=targets[i], rep=rep, prompt_tokens=r["prompt_tokens"], cached=r["cached_tokens"], completion=r["completion_tokens"],
                       decode_tok_s=r["decode_tok_s"], ttft_s=r["ttft_s"], finish=r["finish_reason"], tools=[tc["function"]["name"] for tc in r["tool_calls"]])
            res.append(row)
            print(f"[agent_long] rep {rep} p{i} {row['prompt_tokens']:6d} tok (cached {row['cached']:6d}): decode {row['decode_tok_s']:6.1f} tok/s  completion {row['completion']:4d}  "
                  f"ttft {row['ttft_s']:6.2f}s  {row['finish']} {row['tools']}", flush=True)
            json.dump(dict(rows=res), open(a.out, "w"), indent=1)
    sp = [r["decode_tok_s"] for r in res if r["decode_tok_s"] > 0]
    print(f"[agent_long] median {statistics.median(sp):.2f} mean {statistics.mean(sp):.2f} n {len(sp)}")


if __name__ == "__main__":
    main()
