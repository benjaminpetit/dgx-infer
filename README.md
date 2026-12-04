# dgx-infer

An inference engine for one model, Qwen4-35B-A3B (NVFP4), on one machine, an
NVIDIA DGX Spark / ASUS GX10 (GB10). Written from scratch in C++/CUDA, with a
small Python server in front that speaks the OpenAI and Anthropic APIs.

**This is a hobby project, and it was entirely vibecoded.** I did not write the
code by hand; an AI coding assistant did, and I steered it. It runs on my box for
my own use. Expect rough edges, odd naming and long, noisy docs. It is not meant
for production and comes with no support.

## Why

I wanted a local model that is fast enough to use as a coding agent, without
giving up quality. Most fast setups for this box get their speed by quantising the
model further. This one doesn't: the output is meant to match the reference
(vLLM) as closely as possible, and every speed trick is checked against that.

- Greedy output is token-for-token the same with and without speculative decoding.
- Sampling keeps the exact same distribution.
- The weights, activations and KV cache of the model are never made lossier.
  Only the small draft models are compressed, since their guesses get verified anyway.

## How fast

Numbers from my box (single user unless noted):

| | tok/s |
|---|---|
| Chat, greedy (prose / code / image description) | 83 / 117 / 94 |
| Chat, sampled | 78 / 89 / 94 |
| Coding-agent turns, 20-80K context | ~87 |
| 4 requests at once, total | ~150-180 |
| Prompt processing, cold, 32K / 100K / 250K | 6,080 / 5,460 / 4,770 |

A follow-up turn on a cached 100K-token conversation starts in about 0.6 s.
Context goes up to 524,288 tokens.

What makes it fast:

- Speculative decoding with three kinds of guesses: the model's own MTP head, the
  DFlash2 block drafter, and copying from the prompt (handy when editing code).
- A prefix cache that keeps several conversations around, so long agent sessions
  don't re-read their whole history every turn.
- Hand-written kernels for every layer, mostly running close to the memory
  bandwidth limit of the box.
- Up to 4 requests at a time, verified together in one batch.

## Layout

```
csrc/engine_q4m/   the engine (decode, prefill, speculative decoding, cache, vision)
csrc/loader/       safetensors loading
server/            HTTP server (OpenAI, Anthropic and Responses APIs)
docker/            Dockerfile and compose file
tools/             build script, correctness checks, benchmarks
tests/             CPU tests for the server
docs/              plans and results, in the order the work happened
```

`docs/qwen4_results.md` has every step with its numbers. It is long and was
written as a lab notebook, not as documentation.

## Build and run

It needs CUDA 13 and an sm_121a GPU, so it builds on the box itself, inside the
vLLM container image:

```
tools/q4m_ref/build.sh test
```

Run the server with Docker:

```
docker compose -f docker/compose.q4m.yml up -d --build
curl -s http://localhost:8000/health
```

The compose file expects the model in `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207`,
the DFlash2 drafter and a prebuilt copy of the n-gram embedding table on disk.
See the comments in `docker/compose.q4m.yml` for the paths and switches.

## Using it

Any OpenAI or Anthropic client works:

```python
OpenAI(base_url="http://gx10:8000/v1", api_key="none").chat.completions.create(model="Qwen4-35B-A3B", ...)
Anthropic(base_url="http://gx10:8000", api_key="none").messages.create(model="Qwen4-35B-A3B", ...)
```

Tool calls, thinking on/off, images, streaming and logprobs are supported.
Not supported: `n > 1`, JSON-schema output, `logit_bias`, video.

There is no API key by default and the port is open on the LAN. Set
`DGXI_API_KEY` and `DGXI_BIND=127.0.0.1` if that matters to you.

To use it as the backend of a coding agent that speaks the Anthropic API:

```
export ANTHROPIC_BASE_URL=http://gx10:8000
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=Qwen4-35B-A3B
```

## Tests

CPU only (safe while the server runs):

```
MODEL=~/models/qwen4-35b-a3b-nvfp4-lil tools/server/run_cpu.sh -m pytest -q tests/server tests/conformance
```

The GPU checks in `tools/q4m_cuda` and `tools/q4m_dflash` compare the engine
against reference outputs from vLLM. Those reference files are not in the repo;
they have to be regenerated with the scripts in `tools/ref_dump_q4m`.

## License

MIT, see [LICENSE](LICENSE).
