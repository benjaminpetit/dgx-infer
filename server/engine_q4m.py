"""Engine side of qwen4_moe (docs/qwen4_plan.md 5.4): the host that loads _dgxi_q4m and a FakeEngine with the model's invariants.
server/engine.py holds the EngineHost base class and FakeEngine.

_dgxi_q4m.ServeEngine (csrc/engine_q4m/session.{hpp,cpp}, Q7) has the same load / start / depth / set_cache_budget / cache_clear / cache_stats /
check_memory / mem_info / shutdown surface as the base EngineHost: one worker thread, FIFO, Q4 fast prefill + Q5 speculative decoding, a
multi-entry prefix cache (Q8: light snapshots + copy-on-write KV pages, GreedyDual-Size, a byte budget) for follow-up turns. start(logprobs=N) runs the slow host-logits path (cold prefill + T = 1 decode, no speculation, no snapshot; about 50 tok/s). No PLE n-gram table
options by default: the table is resident. --ngram-table shadow | disk with --ngram-sidecar PATH (built by ngram_sidecar_q4m, docs/qwen4_results.md "PLE
n-gram table offload") moves the 19 GiB table to an NVMe sidecar; GET /dgxi/ngram reports the placement and the reader's counters."""
import asyncio
import contextlib
import contextvars
import json
import logging
import os
import threading
import time

import numpy as np

from server.convert import ServerBusy
from server.config import ngram_engine_opts
from server.engine import SESS_DONE, EngineHost, FakeEngine, NotReady, Overloaded, WARMUP_TEXT  # noqa: F401  (WARMUP_TEXT: the same warm-up prompt)

log = logging.getLogger("dgxi")

LONG_CTX = 131072     # LX: above this served context the automatic cache budget keeps LONG_KEEP_GIB of MemAvailable free
LONG_KEEP_GIB = 16.0
Q4M_VOCAB = 248320  # config.json text_config.vocab_size (the tiktoken ranks + 276 special slots)


_EXEMPT = contextvars.ContextVar("dgxi_admission_exempt", default=False)


def _image_input_on():
    """review 4 (M1): --image-max-count 0 (vision_q4m.LIMITS.max_count, set by the launcher) leaves the 0.83 GiB vision tower unloaded."""
    from server import vision_q4m
    return int(vision_q4m.LIMITS.max_count) != 0


class Admission:
    """review fixes (M2): admission control in front of the expensive CPU work of a request (chat template + tokenisation of up to a 32 MiB body).
    * at most `concurrency` tokenisations run at a time (the rest wait for a slot; the shared thread pool and the event loop stay free for /health
      and the streaming polls);
    * max_queue is checked BEFORE the work: engine depth + tokenisations in flight >= max_queue refuses the request (503), so a flood of big bodies
      costs a counter increment, not a tokenisation.
    Only attached to qwen4_moe hosts (q4m_front_end_hooks); a host without `.admission` keeps the plain asyncio.to_thread of the shared front ends."""

    def __init__(self, host, concurrency=None):
        self.host = host
        if concurrency is None:
            try:
                concurrency = int(os.environ.get("DGXI_TOK_CONCURRENCY", "2"))
            except ValueError:
                concurrency = 2
        self.concurrency = max(1, min(16, concurrency))
        self.inflight = 0  # tokenisations running or waiting for a slot (event-loop thread only)
        self.reading = 0   # review 3 (q10 M7): request bodies being received (up to --max-body-mib each sit in memory until parsed)
        self.refused = 0
        # review 4 (H19): count_tokens (exempt) bodies and tokenisations are counted apart: they cannot push reading + inflight over max_queue and
        # refuse inference, and their own number is bounded
        self.xreading = 0
        self.xinflight = 0
        self.xmax = max(8, 4 * self.concurrency)
        self._sem = None

    @contextlib.contextmanager
    def exempt(self):
        """review 3 (review-2 L7): work that needs no engine (count_tokens) passes the queue check; it still takes a tokenisation slot."""
        tok = _EXEMPT.set(True)
        try:
            yield
        finally:
            _EXEMPT.reset(tok)

    def check(self):
        """Raises ServerBusy when the queue (engine depth + tokenisations in flight + bodies being received) is at max_queue. Not inside exempt() (count_tokens)."""
        if _EXEMPT.get():
            if self.xreading + self.xinflight >= self.xmax:
                self.refused += 1
                raise ServerBusy(f"{self.xreading + self.xinflight} token counts are being received or prepared (max {self.xmax})")
            return
        if self.host.depth() + self.inflight + self.reading >= self.host.cfg.max_queue:
            self.refused += 1
            raise ServerBusy(f"{self.host.depth()} requests queued or running and {self.inflight + self.reading} being received or prepared "
                             f"(max {self.host.cfg.max_queue})")

    async def run(self, fn, *args, **kw):
        self.check()
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.concurrency)
        ctr = "xinflight" if _EXEMPT.get() else "inflight"
        setattr(self, ctr, getattr(self, ctr) + 1)
        try:
            await self._sem.acquire()
        except BaseException:
            setattr(self, ctr, getattr(self, ctr) - 1)
            raise
        try:
            fut = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kw))
        except BaseException:
            self._sem.release()
            setattr(self, ctr, getattr(self, ctr) - 1)
            raise

        def _release(f):
            # review 3 (q10 M7): the slot and the in-flight count are released when the WORK ends, not when the awaiting request is cancelled (the thread keeps
            # running after a client disconnect: releasing earlier let more than `concurrency` tokenisations run, and hid them from check())
            self._sem.release()
            setattr(self, ctr, getattr(self, ctr) - 1)
            if not f.cancelled():
                f.exception()  # retrieved: no "exception was never retrieved" noise for an abandoned request

        fut.add_done_callback(_release)
        return await asyncio.shield(fut)


def check_images(prompt, images):
    """The hand-off contract of image input (docs/qwen4_vision_plan.md): `images` = [(offset, grid_h, grid_w, key, pixels), ...] sorted by offset, with
    pixels a C-contiguous float32 numpy array [grid_h * grid_w, 1536], an even grid, key an int below 2**64, and `prompt` carrying 248056
    (<|image_pad|>) at its grid_h * grid_w // 4 rows from `offset`. RuntimeError (HTTP 400 in the front ends) when it does not hold."""
    from server.vision_q4m import IMAGE_PAD, PATCH_DIM
    P = len(prompt)
    end = 0
    for k, im in enumerate(images):
        if not isinstance(im, (tuple, list)) or len(im) != 5:
            raise RuntimeError(f"images[{k}] must be (offset, grid_h, grid_w, key, pixels)")
        off, gh, gw, key, px = im
        for name, v in (("offset", off), ("grid_h", gh), ("grid_w", gw), ("key", key)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise RuntimeError(f"images[{k}].{name} must be an int")
        if gh < 2 or gw < 2 or gh % 2 or gw % 2:
            raise RuntimeError(f"images[{k}]: the patch grid {gh}x{gw} must be even and at least 2x2")
        if not 0 <= key < 1 << 64:
            raise RuntimeError(f"images[{k}].key must be in [0, 2**64)")
        n = gh * gw // 4
        if off < end or off + n > P:
            raise RuntimeError(f"images[{k}]: rows [{off}, {off + n}) overlap the previous image or leave the prompt of {P} tokens")
        if not (isinstance(px, np.ndarray) and px.dtype == np.float32 and px.flags["C_CONTIGUOUS"] and px.shape == (gh * gw, PATCH_DIM)):
            raise RuntimeError(f"images[{k}].pixels must be a C-contiguous float32 array of shape ({gh * gw}, {PATCH_DIM})")
        if any(int(t) != IMAGE_PAD for t in prompt[off:off + n]):
            raise RuntimeError(f"images[{k}]: the prompt does not carry <|image_pad|> ({IMAGE_PAD}) on its {n} rows from {off}")
        end = off + n


def start_with_images(host, prompt, max_new, stop_ids, sampling, snap_at=(), logprobs=None, images=None):
    """EngineHost.start for a request with images: the same call as server/engine.py:EngineHost.start plus `images=[(offset, grid_h, grid_w, key,
    pixels), ...]` (only called for a non-empty list; the text path never gets here). A request with images and logprobs is refused."""
    if logprobs is not None:
        raise RuntimeError("logprobs are not supported with images")
    check_images(prompt, images)
    eng = host.eng
    if not host.ready or eng is None:
        raise NotReady("loading" if host.error is None else "the engine failed to load; see the server log")
    if eng.depth() >= host.cfg.max_queue:
        raise Overloaded(f"{eng.depth()} requests queued or running (max {host.cfg.max_queue})")
    return eng.start(np.asarray(prompt, np.int32), int(max_new), list(stop_ids), spec=True, spec_k=host.cfg.spec_k,
                     use_cache=not host.cfg.no_cache, snap_at=[int(b) for b in snap_at], **sampling, images=list(images))


def q4m_front_end_hooks(host):
    """The q4m-specific hooks of the shared front ends (see Admission, server/convert.run_cpu, server/anthropic_api): admission control, and
    Anthropic streaming usage reported once, at message_start, after the prefill has told how many tokens came from the cache.
    Image input: `host.vision` (server/vision_api_q4m.py:VisionFront, read by the three front ends), and for a host that is not a Q4mEngineHost (the
    FakeHost of the tests) a `start` that also takes images=."""
    host.admission = Admission(host)
    host.usage_at_start = True
    from server.vision_api_q4m import VisionFront
    host.vision = VisionFront(host)
    if host.vision.svc.error:
        log.warning("qwen4_moe: image input is unavailable: %s", host.vision.svc.error)
    if not isinstance(host, Q4mEngineHost) and not getattr(host, "_q4m_images_start", False):
        orig = host.start

        def start(prompt, max_new, stop_ids, sampling, snap_at=(), logprobs=None, images=None):
            if not images:
                return orig(prompt, max_new, stop_ids, sampling, snap_at=snap_at, **({} if logprobs is None else {"logprobs": logprobs}))
            return start_with_images(host, prompt, max_new, stop_ids, sampling, snap_at, logprobs, images)

        host.start = start
        host._q4m_images_start = True
    return host


class Q4mEngineHost(EngineHost):
    """EngineHost whose engine is the _dgxi_q4m module.

    review fixes (M1): fatal latch. The engine's Runner latches after a sticky CUDA error (ServeEngine.fatal() returns its message). A watcher
    thread (and every readiness check) notices, so that /health turns 500 and requests get an error at once, the cause is logged at CRITICAL, and
    after DGXI_FATAL_EXIT_S seconds (default 10; negative = never) the process exits with status 70: Docker never restarts an unhealthy container
    by itself, but `restart: unless-stopped` restarts an exited one, and a poisoned CUDA context cannot be repaired in-process."""

    def __init__(self, cfg, template=None):
        self._ready = False
        self._fatal = None
        self._fatal_lock = threading.Lock()
        self._exit_timer = None
        self._watch_th = None
        super().__init__(cfg, template)
        q4m_front_end_hooks(self)

    @property
    def ready(self):
        if self._ready:
            self._check_fatal()
        return self._ready and self._fatal is None

    @ready.setter
    def ready(self, v):
        self._ready = v

    def _check_fatal(self):
        eng = self.eng
        f = getattr(eng, "fatal", None) if eng is not None else None
        if f is None or self._fatal is not None:
            return
        try:
            msg = f()
        except Exception:  # noqa: BLE001 - a stub or a dead engine object
            return
        if isinstance(msg, str) and msg:
            self._latch(msg)

    def _latch(self, msg):
        with self._fatal_lock:
            if self._fatal is not None:
                return
            self._fatal = msg
            self.error = f"fatal engine error: {msg}"  # review 3 (q10 M6): the message is set BEFORE the readiness flag drops, so /health never shows "loading"
            self._ready = False
            stopping = self._stop.is_set()  # review 4 (H17): a host that is shutting down starts no exit timer
        log.critical("FATAL: %s. /health is unhealthy now; every request fails; the process exits in %s s so that the container restarts "
                     "(DGXI_FATAL_EXIT_S)", msg, os.environ.get("DGXI_FATAL_EXIT_S", "10"))
        try:
            delay = float(os.environ.get("DGXI_FATAL_EXIT_S", "10"))
        except ValueError:
            delay = 10.0
        if delay >= 0 and delay < 1e9 and not stopping:  # review 2 (M6): inf / nan mean "never", not an OverflowError
            with self._fatal_lock:
                if self._stop.is_set():
                    return
                t = threading.Timer(delay, self._exit_now)
                t.daemon = True
                self._exit_timer = t
                t.start()

    @staticmethod
    def _exit_now():
        log.critical("exiting after a fatal engine error (status 70)")
        logging.shutdown()
        os._exit(70)

    def _watch_fatal(self):
        while not self._stop.wait(1.0):
            self._check_fatal()
            if self._fatal is not None:
                return

    def shutdown(self):
        """review 2 (C1 / M6): the fatal watcher is stopped and joined BEFORE the engine is released (it polls eng.fatal()), and a pending exit timer of a
        latched engine is cancelled (a graceful shutdown must not be killed mid-drain)."""
        self._stop.set()
        th = self._watch_th
        if th is not None and th is not threading.current_thread():
            th.join(5)
        with self._fatal_lock:  # review 4 (H17): _stop is set above, so _latch starts no new timer after this
            t = self._exit_timer
            if t is not None:
                t.cancel()
        super().shutdown()

    def start(self, prompt, max_new, stop_ids, sampling, snap_at=(), logprobs=None, images=None):
        """images: None / [] for a text request (the call below is then the one that was always made), or [(offset, grid_h, grid_w, key, pixels), ...]."""
        if self._fatal is not None:
            raise NotReady(f"the engine failed: {self._fatal}")
        # review 3 (q10 H7): a stop token id outside the vocabulary / int32 reached nanobind as a TypeError (HTTP 500); it is a validation error (400) like the prompt ids
        for t in stop_ids:
            if isinstance(t, bool) or not isinstance(t, int) or t < 0 or t >= Q4M_VOCAB:
                raise RuntimeError(f"stop token id out of range [0, {Q4M_VOCAB})")
        try:
            if images:
                return start_with_images(self, prompt, max_new, stop_ids, sampling, snap_at, logprobs, images)
            return super().start(prompt, max_new, stop_ids, sampling, snap_at=snap_at, logprobs=logprobs)
        except RuntimeError as ex:
            # review fixes (M5): the engine raises EngineUnavailable (a RuntimeError subclass) when it cannot take work (shutting down, fatal):
            # retryable 503 / 529, not the 400 of a validation error
            if type(ex).__name__ == "EngineUnavailable":
                self._check_fatal()
                raise NotReady(str(ex)) from ex
            raise

    def _load(self):
        try:
            import _dgxi_q4m as mod
            opts = dict(getattr(mod, "RECOMMENDED_OPTS", {}), max_seq=self.cfg.max_seq)
            if getattr(self.cfg, "kv_fmt", 0):
                opts["kv_fmt"] = int(self.cfg.kv_fmt)
            opts.update(ngram_engine_opts(self.cfg))  # PLE table placement; nothing is added for the default (resident)
            # the load thread starts before q4m_front_end_hooks sets host.vision, so the checkpoint decides: image input needs its preprocessor_config.json
            if os.path.isfile(os.path.join(str(self.cfg.model), "preprocessor_config.json")) and _image_input_on():  # review 4 (M1)
                opts["vision"] = 1  # phase V: the vision tower (0.83 GiB); --opts '{"vision":0}' leaves it out (image requests then get a 400)
            # speed hunt: the frequency-ordered draft vocabulary (tools/q4m_cuda/q4m_draft_order.py); --opts '{"draft_order":""}' = id order
            dvo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft_order_q4m.bin")
            if os.path.isfile(dvo):
                # the 32768 most frequent tokens cover more text than the first 65536 ids, at half the drafter lm_head read (docs/qwen4_results.md "Speed hunt")
                opts["draft_order"] = dvo
                opts["draft_vocab"] = 32768
            opts.update(json.loads(self.cfg.opts or "{}"))
            self._eng_opts = dict(opts)  # PF review: the effective options (RECOMMENDED_OPTS merged with --opts) for the warm-up sizing
            log.info("loading %s (qwen4_moe) with opts %s", self.cfg.model, opts)
            eng = mod.ServeEngine.load(self.cfg.model, opts)  # minutes; not interruptible
            with self._lock:
                stopped = self._stop.is_set()
                if not stopped:
                    self.eng = eng
            if stopped:
                self._release(eng)
                return
            log.info("engine loaded in %.0f s; warming up", time.time() - self.t0)
            if hasattr(eng, "fatal"):  # review fixes (M1)
                self._watch_th = threading.Thread(target=self._watch_fatal, daemon=True, name="dgxi-fatal-watch")
                self._watch_th.start()
            # Q8: without --cache-gib the prefix-cache budget is what is left after the warm-up: MemAvailable - the 4 GiB reserve - 2 GiB of slack
            # (capped at 32 GiB). Explicit --cache-gib N is taken as given; --no-cache / --cache-gib 0 turn the cache off.
            auto = not getattr(self.cfg, "cache_gib_given", True) and not self.cfg.no_cache
            eng.set_cache_budget(0.0 if self.cfg.no_cache else (1.0 if auto else float(self.cfg.cache_gib)))
            self._warmup(eng)
            if self._stop.is_set():
                return
            eng.cache_clear()
            if auto:
                mi0 = eng.mem_info()
                gib = float(eng.auto_cache_budget())
                # LX (contexts above 131072): the cache holds page copies of a long conversation's KV (about 0.85 GB per 32K-row checkpoint at 26 KB / row,
                # 26 GB for a 1M prompt), and a following long prefill allocates on top. MemAvailable minus 6 GiB (the formula above) was measured to run the
                # box below 10 GiB at max_seq 1M (a 1M cold turn, then its follow-up: the GPU window's watchdog fired). Keep LONG_KEEP_GIB free instead.
                if self.cfg.max_seq > LONG_CTX:
                    gib = max(0.0, min(gib, mi0.get("mem_available", 0) / 2**30 - LONG_KEEP_GIB))
                eng.set_cache_budget(gib)
                self.cfg.cache_gib = gib
                log.info("prefix cache budget %.2f GiB (auto: MemAvailable %.1f GiB after warm-up - 4 GiB reserve - 2 GiB slack, cap 32 GiB)",
                         gib, mi0.get("mem_available", 0) / 2**30)
            if hasattr(eng, "check_memory"):
                eng.check_memory(0.0 if self.cfg.no_cache else float(self.cfg.cache_gib))
                mi = eng.mem_info()
                log.info("memory after warm-up: %.1f GiB free (MemAvailable %.1f GiB), max_seq %d, kv %s",
                         mi["free"] / 2**30, mi.get("mem_available", 0) / 2**30, self.cfg.max_seq,
                         "fp8" if opts.get("kv_fmt", 0) else "bf16")
                if opts.get("ngram_mode", 0):
                    log.info("PLE n-gram table: %s, %.2f GiB resident, host cache %.0f MiB, pinned staging %.1f MiB",
                             self.cfg.ngram_table, mi.get("ple_resident_bytes", 0) / 2**30, mi.get("ple_host_bytes", 0) / 2**20,
                             mi.get("ple_pinned_bytes", 0) / 2**20)
            with self._lock:
                if self._stop.is_set() or self._fatal is not None:  # review 4 (H17): a latch during warm-up stays unready
                    return
                self.ready = True
            log.info("ready (%.0f s)", time.time() - self.t0)
        except Exception as ex:  # noqa: BLE001
            if self._stop.is_set():
                log.info("engine load interrupted by shutdown: %s", ex)
                return
            log.exception("engine load failed")
            self.error = f"{type(ex).__name__}: {ex}"


    # ---- warm-up (review fixes L8 + Q9 slots + review 2 M1): ONE method. Every graph a request would capture is captured here: per slot the verify graphs of
    # K = 1..7, greedy and sampled (solo graphs are per slot), the prefill workspace of a 4096-row compute step, and a concurrent round on every slot.
    # Lengths are clamped to the smallest slot (small --max-seq / --slot-ctx deployments), every session of the batched round is cancelled on stop and an
    # error of any of them is raised.
    def _run_warm(self, s):
        while s.poll(1000)[1] != SESS_DONE:
            if self._stop.is_set():
                s.cancel()
                return False
        if s.finish_reason == "error":
            raise RuntimeError(f"warm-up failed: {s.error}")
        return True

    def _warmup(self, eng):
        super()._warmup(eng)
        if self._stop.is_set():
            return
        ids = None
        if self.template is not None:
            ids = self.template.prompt_ids([{"role": "user", "content": WARMUP_TEXT}])
        if not ids:
            ids = list(range(1000, 1300))
        ms = int(self.cfg.max_seq)
        n = int(eng.n_slots()) if hasattr(eng, "n_slots") else 1
        room = ms
        try:  # the smallest slot bounds a warm-up request that is pinned to it
            caps = [int(x["cap"]) for x in eng.slot_info()] if hasattr(eng, "slot_info") else []
            if caps:
                room = min(ms, min(caps))
        except Exception:  # noqa: BLE001 - a stub
            pass
        P = max(1, min(len(ids), room - 32 if room >= 64 else room // 2))
        max_new = max(1, min(24, room - P - 1))
        wids = np.asarray(ids[:P], np.int32)
        done = {self.cfg.spec_k, -1, 3}
        for kw in ({}, dict(temperature=1.0, top_k=20, top_p=0.95, seed=1)):
            for k in range(1, 8):  # L8: the K the first warm-up (cfg.spec_k, auto, 3) did not use
                if k in done:
                    continue
                if self._stop.is_set() or not self._run_warm(eng.start(wids, max_new, [], spec=True, spec_k=k, **kw)):
                    return
        # A2: adaptive DFlash verify width: the graphs of every (T, kq) key of a greedy default-k request, per slot (solo graphs are per slot)
        kq = int(eng.df_adapt_kq()) if hasattr(eng, "df_adapt_kq") else 0
        if kq > 0:
            try:
                log.info("warm-up: adaptive DFlash graphs T=2..%d (kq %d) on %d slot(s)", kq + 1, kq, max(1, n))
                for slot in range(max(1, n)):
                    for T in range(2, kq + 2):
                        eng.df_force_t(T)
                        if self._stop.is_set() or not self._run_warm(eng.start(wids, max(4, min(8, max_new)), [], spec=True, spec_k=-1, slot=slot, use_cache=False)):
                            return
            finally:
                eng.df_force_t(0)
        # PLD1: greedy prompt-lookup drafting (DGXI_PLD=1): the graphs a PLD cycle needs: T = 7, 8 at the query width (kept query), and T = 2..8 without the query pass
        # (noq bit), plus the stand-alone query graph (captured by the cycle after a noq cycle). One forced cycle per key (junk drafts, the target verifies).
        if kq > 0 and hasattr(eng, "df_pld_force") and hasattr(eng, "pld_on") and eng.pld_on():
            try:
                skip = bool(eng.pld_skip())
                # skip on (default): every PLD cycle is query-skipped (T = 2..8) and the cycle after it captures the stand-alone query graph; skip off: only T = kq + 2..8 are new (kept query)
                keys = [(m, True) for m in range(1, 8)] if skip else [(m, False) for m in range(kq + 1, 8)]
                log.info("warm-up: PLD graphs (%s) on %d slot(s)", "T=2..8 without the query pass + query graph" if skip else "T=%d..8 with the query pass" % (kq + 2), max(1, n))
                for slot in range(max(1, n)):
                    for m, noq in keys:
                        eng.df_pld_force(m, noq)
                        if self._stop.is_set() or not self._run_warm(eng.start(wids, max(4, min(8, max_new)), [], spec=True, spec_k=-1, slot=slot, use_cache=False)):
                            return
            finally:
                eng.df_pld_force(0, False)
        # PLD2 (DGXI_PLD_MTP=1): PLD cycles inside the MTP solo cycle use the MTP verify keys T = 2..8 (K = 1..7 above only warmed them on the default slot): capture them per slot, sampled
        # screened (top_k 20) and unscreened (top_k 0), and greedy MTP (greedy-with-penalties shares the sampled keys) when the default drafter of greedy requests is the MTP.
        if hasattr(eng, "spec_pld_force") and hasattr(eng, "pld_mtp_on") and eng.pld_mtp_on():
            try:
                log.info("warm-up: PLD2 graphs (MTP verify T=2..8, sampled screened / unscreened) on %d slot(s)", max(1, n))
                kws = [dict(temperature=1.0, top_k=20, top_p=0.95, seed=1), dict(temperature=1.0, top_k=0, top_p=0.95, seed=1)]
                if not (hasattr(eng, "df_adapt_kq") and int(eng.df_adapt_kq()) > 0):
                    kws.append({})
                for slot in range(max(1, n)):
                    for m in range(1, 8):
                        for kw in kws:
                            eng.spec_pld_force(m)
                            ok = self._run_warm(eng.start(wids, max(4, min(8, max_new)), [], spec=True, spec_k=-1, slot=slot, use_cache=False, **kw))
                            eng.spec_pld_force(0)
                            if self._stop.is_set() or not ok:
                                return
            finally:
                eng.spec_pld_force(0)
        # A3: the same for sampled requests (key + 2048): only when sampled requests draft with DFlash at all (DGXI_DF_SAMPLED=1) and their width is adaptive
        kqs = int(eng.df_adapt_kq(True)) if hasattr(eng, "df_adapt_kq") else 0
        if kqs > 0 and os.environ.get("DGXI_DF_SAMPLED") == "1":
            try:
                log.info("warm-up: adaptive sampled DFlash graphs T=2..%d (kq %d) on %d slot(s)", kqs + 1, kqs, max(1, n))
                for slot in range(max(1, n)):
                    for T in range(2, kqs + 2):
                        eng.df_force_t(T)
                        if self._stop.is_set() or not self._run_warm(eng.start(wids, max(4, min(8, max_new)), [], spec=True, spec_k=-1, slot=slot, use_cache=False,
                                                                                temperature=1.0, top_k=20, top_p=0.95, seed=1)):
                            return
                        # the screened head (top_k 20) and the unscreened one (top_k 0) have different graph keys (bit 15): warm both
                        if self._stop.is_set() or not self._run_warm(eng.start(wids, max(4, min(8, max_new)), [], spec=True, spec_k=-1, slot=slot, use_cache=False,
                                                                                temperature=1.0, top_k=0, top_p=0.95, seed=1)):
                            return
            finally:
                eng.df_force_t(0)
        # Q9b: a prefill step computes up to `compute_chunk` (4096) rows, which grows the prefill workspace (about 1 GiB) on the first long prompt: do it now,
        # before the prefix-cache budget is taken from the memory that is left (no cache entry: use_cache off)
        # PF: with --opts '{"compute_chunk": N}' (N > 4096, e.g. 8192) the workspace is grown for N rows (the warm-up prompt must reach one full step)
        try:
            pf_cc = int(getattr(self, "_eng_opts", {}).get("compute_chunk", 4096))
        except Exception:  # noqa: BLE001
            pf_cc = 4096
        pf_rows = max(4200, pf_cc + 104)
        if room >= pf_rows + 64:
            junk = np.asarray([1000 + (i * 7919) % 200000 for i in range(pf_rows)], np.int32)
            if self._stop.is_set() or not self._run_warm(eng.start(junk, 2, [], spec=True, spec_k=-1, use_cache=False)):
                return
        if n <= 1 or self._stop.is_set():
            return
        Ps = max(2, min(300, room - 80))
        sids = np.asarray(ids[:Ps] if len(ids) >= Ps else (list(ids) + list(range(1000, 1000 + Ps)))[:Ps], np.int32)
        mn = max(1, min(64, room - Ps - 20))
        for slot in range(n):  # every slot has its own solo graphs: capturing them at the first request in that slot would stall it
            for kw in ({}, dict(temperature=1.0, top_k=20, top_p=0.95, seed=1)):
                if self._stop.is_set() or not self._run_warm(eng.start(sids, mn, [], spec=True, spec_k=-1, slot=slot, **kw)):
                    return
        # a concurrent round on every slot: one cycle of the all-slots batched graph with real data (the first one pays the page-in of its kernels)
        ss = [eng.start(sids, max(1, min(48, mn)), [], spec=True, spec_k=-1, slot=slot) for slot in range(n)]
        for i, s in enumerate(ss):
            if not self._run_warm(s):
                for t in ss[i + 1:]:
                    t.cancel()
                return

    # ---- Q9 concurrency: /dgxi/slots
    def slots_stats(self):
        eng = self.eng
        if eng is None or not hasattr(eng, "slot_info"):
            return {}
        return {"slots": list(eng.slot_info()), "active": int(eng.active()), "queued": max(0, int(eng.depth()) - int(eng.active())),
                "batch": dict(eng.batch_stats())}
    # ---- end Q9


class Q4mFakeEngine(FakeEngine):
    """FakeEngine that also rejects what the real q4m engine would: a prompt id outside the vocabulary (a RuntimeError from start,
    which the front ends map to 400). Everything else (FIFO, scripted tokens, stats) is FakeEngine's. An `images=` argument (image input) is checked
    against the hand-off contract (check_images) and kept: `engine.last_images`, `session.images` / `session.kwargs["images"]`."""

    def start(self, tokens, max_new, stop=(), **kw):
        t = np.asarray(tokens)
        if t.size and (int(t.min()) < 0 or int(t.max()) >= Q4M_VOCAB):
            raise RuntimeError(f"token id out of range [0, {Q4M_VOCAB})")
        images = kw.get("images")
        if images is not None:  # image hand-off: the contract is checked here as the real engine does; the session keeps what it received
            check_images(t, images)
            if kw.get("logprobs") is not None:
                raise RuntimeError("logprobs are not supported with images")
        s = super().start(tokens, max_new, stop, **kw)
        s.images = images  # == s.kwargs["images"]; None for a text request
        self.last_images = images
        self.last_prompt = [int(x) for x in t]  # the prompt ids the engine received (tests)
        return s
