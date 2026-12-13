"""One generation: Session + OutputPipeline + timings, shared by the OpenAI and Anthropic front ends."""
import asyncio
import contextlib
import logging
import os
import time

from starlette.responses import StreamingResponse

from server.engine import SESS_DONE, SESS_QUEUED, iterate
from server.textstream import OutputPipeline

log = logging.getLogger("dgxi")


def coalesce(ev):
    """Merge consecutive reasoning / content events of one poll batch (order kept, tool calls separate)."""
    out = []
    for k, v in ev:
        if k in ("reasoning", "content"):
            if not v:
                continue
            if out and out[-1][0] == k:
                out[-1] = (k, out[-1][1] + v)
                continue
        out.append((k, v))
    return out


def snap_points(ids, im_start_id, P=None):
    """7.3.5 snapshot points: floor64 of b_sys (end of a leading system block) and of b_hist (the start of the last
    <|im_start|>, i.e. the history before the generation prompt). Every boundary sits just before an <|im_start|> special
    token, so the prompt's ids up to it equal the ids of the prefix rendered alone (special tokens split the text)."""
    if im_start_id is None:
        return []
    P = len(ids) if P is None else P
    starts = [i for i, t in enumerate(ids) if t == im_start_id]
    bs = []
    if len(starts) >= 2:
        bs.append(starts[1])  # after the first block (system + tools when the prompt starts with one)
    if starts:
        bs.append(starts[-1])
    return sorted({b // 64 * 64 for b in bs if 256 <= b // 64 * 64 < P})


class Gen:
    def __init__(self, host, tok, prompt, max_new, stop_ids, stop_strings, sampling, start_reasoning, api="", debug=False,
                 tools=None, logprobs=None):
        """tools: None, or a ToolSpec (server/convert.py) whose parser is enabled (tool_choice other than none).
        logprobs: None, or N (0..20) alternatives per token (7.4 host-logits path)."""
        self.host = host
        self.tok = tok
        self.logprobs = logprobs
        self._open_events = []  # review 4 (M3): the events() generators handed out; the streaming response closes them
        self.lps = []  # (lp, [(id, lp)]) per generated token (7.4)
        self.prompt = prompt
        self.P = len(prompt)
        self.max_new = max_new
        self.stop_ids = stop_ids
        self.sampling = sampling
        self.api = api
        self.debug = debug
        if tools is not None and tools.parse:
            self.pipe = OutputPipeline(tok, start_reasoning, stop_strings, stop_ids, tools=tools.by_name,
                                       forced_prefix=tools.forced_prefix, parallel=tools.parallel)
        else:
            self.pipe = OutputPipeline(tok, start_reasoning, stop_strings, stop_ids)
        self.snap_at = getattr(tok, "snap_points", snap_points)(prompt, tok.token_to_id("<|im_start|>"))  # qwen4_moe: Tok4.snap_points
        self.images = getattr(prompt, "images", None)  # qwen4_moe image input (server/vision_api_q4m.py:Q4mPrompt); a plain list of ids has none
        self.sess = None
        self.state = SESS_QUEUED
        self.finish = None  # pipeline finish reason
        self.error = None
        self.t_req = time.perf_counter()
        self.t_first = None
        self.t_end = None
        self.engine_stats = {}

    def start(self):
        """Raises Overloaded / NotReady (mapped by the caller)."""
        kw = {} if self.logprobs is None else {"logprobs": self.logprobs}
        if self.images:
            kw["images"] = list(self.images)
        self.sess = self.host.start(self.prompt, self.max_new, self.stop_ids, self.sampling, snap_at=self.snap_at, **kw)
        if self.images:  # qwen4_moe: the pixels (up to GBs) now belong to the engine; the handler keeps `ids` alive for the whole stream, so drop ours
            self.images = None
            self.prompt.images = ()

    def abort(self):
        """H1/C9: cancel the engine session unless it already finished (idempotent). A request that started a session
        and then went away before (or without) consuming its events must not leave it running in the FIFO."""
        if self.sess is not None and self.state != SESS_DONE:
            try:
                self.sess.cancel()
            except Exception:  # noqa: BLE001
                log.exception("session cancel failed")

    def _pull_logprobs(self):
        if self.logprobs is None or self.sess is None:
            return
        lp, ids, vals = self.sess.logprobs(len(self.lps))
        for a, b, c in zip(lp, ids, vals):
            self.lps.append((float(a), list(zip(b, c))))

    def lp_entries(self, a, b):
        """OpenAI chat `logprobs.content` entries of counted tokens [a, b) (the tokens that reached text and usage)."""
        out = []
        for i in range(a, min(b, len(self.lps), len(self.pipe.token_ids))):
            t = self.pipe.token_ids[i]
            lp, top = self.lps[i]
            s, by = self.tok.token_bytes(t)
            tops = []
            for j, v in top:
                sj, bj = self.tok.token_bytes(j)
                tops.append({"token": sj, "logprob": v, "bytes": bj})
            out.append({"token": s, "logprob": lp, "bytes": by, "top_logprobs": tops})
        return out

    def events(self):
        """Yields lists of pipeline events; an empty list is a keep-alive tick (no news in the last poll).
        review 4 (M3): the generator is remembered so that GenStreamingResponse can aclose() it when a stream is abandoned at a yield (disconnect):
        its finally (stats, _log, session release) then runs at once instead of at garbage collection."""
        g = self._events()
        self._open_events.append(g)
        return g

    async def _events(self):
        it = iterate(self.sess)
        cancelled_for_stop = False  # stop string, or the first call with parallel tool calls off
        try:
            async for toks, st in it:
                self.state = st
                if toks:
                    self._pull_logprobs()  # entries are stored before their tokens are pushed
                ev = self.pipe.feed(toks) if toks else []
                if (self.pipe.stopped is not None or self.pipe.done and not self.pipe.eos) and not cancelled_for_stop:
                    cancelled_for_stop = True
                    self.sess.cancel()  # extra tokens already generated are dropped from text and usage
                if st == SESS_DONE:
                    reason = self.sess.finish_reason
                    if reason == "error":
                        self.error = self.sess.error or "engine error"
                    ev += self.pipe.finish(reason)
                    self.finish = ev[-1][1]
                if any(e[0] in ("reasoning", "content", "tool_call") for e in ev) and self.t_first is None:
                    self.t_first = time.perf_counter()
                yield ev
        finally:
            await it.aclose()
            self.t_end = time.perf_counter()
            if self.sess is not None:
                try:
                    self.engine_stats = self.sess.stats()
                except Exception:  # noqa: BLE001
                    self.engine_stats = {}
            if self.finish is None:
                self.finish = "cancelled"
            self._log()

    async def collect(self, is_disconnected=None):
        """Non-stream: run to the end; cancels when the client goes away. Returns (reasoning, content, [ToolCall])."""
        rs, cs, calls = [], [], []

        async def run():
            async with contextlib.aclosing(self.events()) as evs:
                async for ev in evs:
                    for k, v in ev:
                        if k == "reasoning":
                            rs.append(v)
                        elif k == "content":
                            cs.append(v)
                        elif k == "tool_call":
                            calls.append(v)

        task = asyncio.ensure_future(run())
        disconnected = False
        try:
            if is_disconnected is not None:
                while not task.done():
                    done, _ = await asyncio.wait({task}, timeout=0.25)
                    if not done and await is_disconnected():
                        disconnected = True
                        task.cancel()
                        break
            await task
        except asyncio.CancelledError:
            # H1/C9: only the client going away is swallowed; a server-side cancel (shutdown, timeout) propagates
            if not disconnected:
                raise
        finally:
            if not task.done():  # the outer task was cancelled while waiting: do not leave `run` orphaned
                task.cancel()
                try:
                    await task
                except BaseException:  # noqa: BLE001 - the cancellation of `run` itself
                    pass
            self.abort()
        return "".join(rs), "".join(cs), calls

    def usage(self):
        return dict(prompt_tokens=self.P, completion_tokens=self.pipe.completion_tokens,
                    cached_tokens=int(self.engine_stats.get("cached_tokens", 0) or 0),
                    reasoning_tokens=self.pipe.reasoning_tokens)

    def debug_info(self):
        return {"token_ids": list(self.pipe.token_ids), "stats": self.engine_stats,
                "http_ttft_ms": (self.t_first - self.t_req) * 1000 if self.t_first else None}

    def _log(self):
        if not self.error and not getattr(getattr(self.host, "cfg", None), "log_requests", True):  # D8: --log-requests gates it; failures always log
            return
        st = self.engine_stats or {}
        n = self.pipe.completion_tokens
        dms = st.get("decode_ms", 0) or 0
        tps = (st.get("completion_tokens", 0) - 1) / dms * 1000 if dms > 0 else 0.0
        tpc = st.get("emitted", 0) / st["cycles"] if st.get("cycles") else 0.0
        http_ttft = (self.t_first - self.t_req) * 1000 if self.t_first else -1
        src = ("cold", "live", "snap")[int(st.get("cache_src", 0) or 0)] if st else "-"
        if st.get("cache_light"):  # 8.6: light snapshot; MB of saved rows copied back by the restore
            src += f",light,restored={(st.get('restore_bytes', 0) or 0) / 2**20:.0f}MB"
        if st.get("cow_bytes"):  # 8.6: rows of parked conversations copied out before this request overwrote them
            src += f",cow={st['cow_bytes'] / 2**20:.0f}MB"
        if self.logprobs is not None:
            src += f",logprobs={self.logprobs}"
        conc = ""  # ---- Q9 concurrency: slot, how many requests were active at most, cycles run alone / batched, wait for the first prefill chunk
        if st.get("slot", -1) is not None and st.get("slot", -1) >= 0:
            conc = (f" slot={st['slot']} active<={st.get('peak_active', 0)} cycles={st.get('solo_cycles', 0)}solo+{st.get('batch_cycles', 0)}batch"
                    f" pf_wait={st.get('prefill_wait_ms', 0):.0f}ms pf_chunks={st.get('prefill_chunks', 0)}")
        # ---- end Q9
        if st and "drafter" in st:  # S4: drafter used (dflash / mtp; dflash->mtp = given up for a batched cycle), accepted tokens per position (acc / tries)
            drf = ("mtp", "dflash")[int(st.get("drafter", 0) or 0)]
            if int(st.get("drafter", 0) or 0) and not int(st.get("drafter_end", 0) or 0):
                drf = "dflash->mtp"
            tr, ac = st.get("tries") or [], st.get("acc") or []
            pos = "/".join(f"{(a / t):.2f}" for a, t in list(zip(ac, tr))[:3] if t) if tr else ""
            conc += f" drafter={drf}" + (f" acc_pos={pos}" if pos else "")
        if st.get("pld"):  # PLD shadow measurement (DGXI_PLD_SHADOW=1): aggregates of the request, log only
            conc += " pld[" + str(st["pld"]) + "]"
        log.info("%s P=%d cached=%d(%s) completion=%d ttft_engine=%.0fms ttft_http=%.0fms queue=%.0fms decode=%.1f tok/s "
                 "tok/cycle=%.2f finish=%s%s%s%s", self.api, self.P, st.get("cached_tokens", 0) or 0, src, n, st.get("ttft_ms", 0) or 0,
                 http_ttft, st.get("queue_ms", 0) or 0, tps, tpc, self.finish,
                 f" tool_calls={self.pipe.tool_calls}" if self.pipe.tool_calls else "", f" error={self.error}" if self.error else "", conc)


def debug_wanted(request):
    """review 4 (M20): `x-dgxi-debug: 1` returns generated token ids and engine stats. Default: honoured when the server has no API key (as always:
    an open server), refused when DGXI_API_KEY is set (a keyed server does not hand internals to every key holder) unless DGXI_DEBUG_HEADER=1.
    DGXI_DEBUG_HEADER=0 refuses it always."""
    if request.headers.get("x-dgxi-debug") != "1":
        return False
    mode = os.environ.get("DGXI_DEBUG_HEADER", "").strip()
    if mode in ("0", "1"):
        return mode == "1"
    return not getattr(request.app.state.cfg, "api_key", "")


class GenStreamingResponse(StreamingResponse):
    """A StreamingResponse that cancels the engine session when the response ends for any reason (H1/C9): a disconnect
    before the generator first runs, an exception while it yields the first frames, or a plain early close."""

    def __init__(self, content, gen, **kw):
        super().__init__(content, **kw)
        self._gen = gen

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._gen.abort()
            for g in list(getattr(self._gen, "_open_events", ())):  # review 4 (M3)
                try:
                    await g.aclose()
                except Exception:  # noqa: BLE001 - already running / finished
                    pass
