"""EngineHost (the base of Q4mEngineHost: its loader lives in server/engine_q4m.py) and FakeEngine (CPU tests), plus the async token iterator."""
import asyncio
import logging
import threading
import time

import numpy as np

log = logging.getLogger("dgxi")

SESS_QUEUED, SESS_RUNNING, SESS_DONE = 0, 1, 2

STAT_KEYS = ("cycles", "emitted", "syncs", "hist", "acc", "tries", "k_used", "prefill_ms", "mtp_prefill_ms", "begin_ms",
             "decode_ms", "cycle_ms", "chain_ms", "gap_ms", "gap_n", "vt_ms", "vt_n", "drafts_made", "drafts_used", "chain_n",
             "prompt_tokens", "completion_tokens", "cached_tokens", "cache_src", "restore_ms", "cache_save_ms", "queue_ms",
             "ttft_ms", "cache_light", "restore_bytes", "cow_bytes", "ckpts", "drafter", "drafter_end")  # S4: drafter, drafter_end


class Overloaded(Exception):
    pass


class NotReady(Exception):
    pass


WARMUP_TEXT = ("You are reviewing a short design note. Read it and answer the question at the end.\n\n" +
               "The service keeps one model in memory and serves one request at a time. Requests wait in a FIFO queue; "
               "streaming responses send tokens as soon as the engine produces them. " * 12 +
               "\n\nQuestion: what happens to a second request that arrives during a generation?")


class EngineHost:
    """Base of Q4mEngineHost: the engine is loaded by `_load` on a background thread (the load releases the GIL, so /health answers meanwhile)."""

    def __init__(self, cfg, template=None):
        self.cfg = cfg
        self.template = template
        self.ready = False
        self.error = None
        self.eng = None
        self.t0 = time.time()
        self._lock = threading.Lock()  # H1/C12: guards self.eng / self.ready against _load() vs shutdown()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._load, daemon=True)
        self._th.start()

    @staticmethod
    def _release(eng):
        if eng is not None and hasattr(eng, "shutdown"):
            log.info("shutting down the engine")
            eng.shutdown()

    def _load(self):
        raise NotImplementedError("EngineHost is a base class: the engine loader is Q4mEngineHost._load (server/engine_q4m.py)")

    def _warmup(self, eng):
        if self.template is not None:
            ids = self.template.prompt_ids([{"role": "user", "content": WARMUP_TEXT}])
        else:
            ids = list(range(1000, 1300))
        # D8: a small --max-seq must still leave room for the warm-up prompt and its decode steps
        ms = int(self.cfg.max_seq)
        P = max(1, min(len(ids), ms - 32 if ms >= 64 else ms // 2))
        max_new = max(1, min(96, ms - P - 1))
        ids = np.asarray(ids[:P], np.int32)
        for kw in ({}, dict(temperature=1.0, top_k=20, top_p=0.95, seed=1)):
            for k in sorted({self.cfg.spec_k, -1, 3}):
                if self._stop.is_set():
                    return
                s = eng.start(ids, max_new, [], spec=True, spec_k=k, **kw)
                while s.poll(1000)[1] != SESS_DONE:
                    if self._stop.is_set():
                        s.cancel()
                        return
                if s.finish_reason == "error":
                    raise RuntimeError(f"warm-up failed: {s.error}")

    def depth(self):
        eng = self.eng
        return eng.depth() if eng is not None else 0

    def cache_stats(self):
        eng = self.eng
        if eng is None or not hasattr(eng, "cache_stats"):
            return {}
        d = dict(eng.cache_stats())
        ng = self.ngram_stats()
        if ng.get("mode", 0):  # only when the table is offloaded: the default's /dgxi/cache is exactly what it was
            d["ngram"] = ng
        return d

    def ngram_stats(self):
        """PLE table placement and the sidecar reader's counters ({"mode": 0, ...} when the table is resident)."""
        eng = self.eng
        if eng is None or not hasattr(eng, "ngram_stats"):
            return {"mode": 0, "mode_name": "resident"}
        return dict(eng.ngram_stats())

    def start(self, prompt, max_new, stop_ids, sampling, snap_at=(), logprobs=None):
        """logprobs: None, or N in 0..20 (7.4: the host-logits path, no speculation, no cache)."""
        eng = self.eng
        if not self.ready or eng is None:
            raise NotReady("loading" if self.error is None else "the engine failed to load; see the server log")  # H1/C7
        if eng.depth() >= self.cfg.max_queue:
            raise Overloaded(f"{eng.depth()} requests queued or running (max {self.cfg.max_queue})")
        kw = {} if logprobs is None else {"logprobs": int(logprobs)}
        return eng.start(np.asarray(prompt, np.int32), int(max_new), list(stop_ids), spec=True, spec_k=self.cfg.spec_k,
                         use_cache=not self.cfg.no_cache, snap_at=[int(b) for b in snap_at], **sampling, **kw)

    def shutdown(self):
        """7.4: SIGTERM / lifespan shutdown: cancel and join the Runner worker, free the engine. H1/C12: safe against a
        _load() still running: it never sets `ready` afterwards, frees an engine that finishes loading later itself, and a
        warm-up in progress is stopped and joined before the engine is shut down."""
        self._stop.set()
        with self._lock:
            eng, self.eng = self.eng, None
            self.ready = False
        th = getattr(self, "_th", None)
        if eng is not None and th is not None and th is not threading.current_thread():
            th.join(30)  # the warm-up loop sees _stop within one 1 s poll
            if th.is_alive():  # the loader is still using the engine: shutting it down now would race with it
                log.error("engine loader still running after 30 s; skipping engine shutdown (the process is exiting)")
                return
        self._release(eng)


async def iterate(sess, poll_ms=100):
    """Yields (tokens, state) per poll; cancels the session if the consumer stops early (disconnect, stop string)."""
    done = False
    try:
        while True:
            toks, st = await asyncio.to_thread(sess.poll, poll_ms)
            yield list(toks), st
            if st == SESS_DONE:
                done = True
                return
    finally:
        if not done:
            sess.cancel()


# ------------------------------------------------------------------------------------------------ FakeEngine (tests, --fake)
class FakeSession:
    def __init__(self, script, prompt, max_new, stop, chunk=3, delay=0.005, finish_error=None, prefill_s=0.0):
        self._cv = threading.Condition()
        self._pending = []
        self._state = SESS_QUEUED
        self._cancel = False
        self.finish_reason = ""
        self.error = ""
        self.cancelled_called = False
        self._stats = {k: 0 for k in STAT_KEYS}
        self._stats.update(hist=[0] * 9, acc=[0] * 8, tries=[0] * 8, k_used=[0] * 8, vt_ms=[0.0] * 9, vt_n=[0] * 9,
                           prompt_tokens=len(prompt))
        self._args = (list(script), int(max_new), set(stop), chunk, delay, finish_error)
        self.prefill_s = prefill_s  # RUNNING without tokens for this long first (a long prefill; cancellable, as 8.6)
        self.prompt = list(prompt)
        self._emitted = []
        self.thread = None
        self.released = False

    def release(self):
        """Drop the payload (prompt, scripted tokens, emitted tokens) of a finished session."""
        with self._cv:
            self.prompt, self._emitted, self._args = [], [], ([], 0, set(), 1, 0, None)
            self.released = True

    def _run(self, queue_wait=None):
        script, max_new, stop, chunk, delay, finish_error = self._args
        if queue_wait is not None:
            queue_wait.wait()
        with self._cv:
            if self._cancel:
                self.finish_reason = "cancelled"
                self._state = SESS_DONE
                self._cv.notify_all()
                return
            self._state = SESS_RUNNING
            if self.prefill_s > 0:
                end = time.monotonic() + self.prefill_s
                while not self._cancel and time.monotonic() < end:
                    self._cv.wait(end - time.monotonic())
        t0 = time.perf_counter()
        out = []
        reason = "length"
        i = 0
        while True:
            if self._cancel:
                reason = "cancelled"
                break
            if finish_error and len(out) >= finish_error[0]:
                reason = "error"
                self.error = finish_error[1]
                break
            if len(out) >= max_new or i >= len(script):
                reason = "length"
                break
            batch = []
            while i < len(script) and len(batch) < chunk and len(out) + len(batch) < max_new:
                t = script[i]
                i += 1
                batch.append(t)
                if t in stop:
                    break
            out.extend(batch)
            with self._cv:
                self._emitted = list(out)
                self._pending.extend(batch)
                self._stats["completion_tokens"] = len(out)
                if self._stats["ttft_ms"] == 0:
                    self._stats["ttft_ms"] = (time.perf_counter() - t0) * 1000
                self._cv.notify_all()
            if batch and batch[-1] in stop:
                reason = "stop"
                break
            time.sleep(delay)
        with self._cv:
            self._stats["decode_ms"] = (time.perf_counter() - t0) * 1000
            self.finish_reason = reason
            self._state = SESS_DONE
            self._cv.notify_all()

    def poll(self, timeout_ms=50):
        with self._cv:
            self._cv.wait_for(lambda: self._pending or self._state == SESS_DONE, timeout_ms / 1000)
            out, self._pending = self._pending, []
            return out, self._state

    def logprobs(self, start=0):
        """Synthetic log-probs (tests): token i gets -0.05 - 0.1 * (i % 5); alternatives are the token and ids 1.. below it."""
        n = int(self.kwargs.get("logprobs", -1)) if hasattr(self, "kwargs") else -1
        with self._cv:
            m = self._stats["completion_tokens"]
        toks = self._emitted[start:m]
        lp = [-0.05 - 0.1 * ((start + i) % 5) for i in range(len(toks))]
        ids = [([t] + [k + 1 for k in range(max(0, n) - 1)])[:max(0, n)] for t in toks]
        vals = [([v] + [v - 6.0 - k for k in range(max(0, n) - 1)])[:max(0, n)] for v in lp]
        return lp, ids, vals

    def cancel(self):
        self.cancelled_called = True
        with self._cv:
            self._cancel = True
            self._cv.notify_all()

    def stats(self):
        with self._cv:
            return dict(self._stats)


class FakeEngine:
    """Same start / depth API as _dgxi.Engine. Replays `script` (token ids) in chunks of 3 every 5 ms, FIFO, one at a time."""

    def __init__(self, script=None):
        self.script = list(script or [])
        self.finish_error = None  # (after_n_tokens, message)
        self.sessions = []
        self._lock = threading.Lock()
        self._last = None
        self.hold = None  # threading.Event: when set to an unset Event, sessions wait for it before running
        self.prefill_s = 0.0  # seconds each session stays RUNNING before its first token (a long prefill)

    def start(self, tokens, max_new, stop=(), **kw):
        if len(tokens) == 0:
            raise RuntimeError("empty prompt")
        s = FakeSession(self.script, tokens, max_new, stop, finish_error=self.finish_error, prefill_s=self.prefill_s)
        s.kwargs = kw
        hold = self.hold
        with self._lock:  # H1/D7: the FIFO link (_last) is read and replaced atomically; the thread is started under the lock
            prev = self._last  # so that a successor always finds `prev.thread` started
            self._last = s
            self.sessions.append(s)
            for x in self.sessions[:-self.KEEP]:  # bounded memory: old finished sessions drop their payload (the list keeps
                if x._state == SESS_DONE and not x.released:  # its indices stable for tests that index it)
                    x.release()

            def run():
                if prev is not None and prev.thread is not None:
                    prev.thread.join()
                s._run(hold)

            s.thread = threading.Thread(target=run, daemon=True)
            s.thread.start()
        return s

    KEEP = 256

    def ngram_stats(self):  # the PLE table placement of the (fake) engine: tests set .ngram to a dict
        return dict(getattr(self, "ngram", None) or {"mode": 0, "mode_name": "resident"})

    def depth(self):
        with self._lock:
            return sum(1 for s in self.sessions if s._state != SESS_DONE)


class FakeHost(EngineHost):
    def __init__(self, cfg, template=None, engine=None):  # noqa: D401 - no load thread
        self.cfg = cfg
        self.template = template
        self.eng = engine or FakeEngine()
        self.ready = True
        self.error = None
        self.t0 = time.time()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = None
