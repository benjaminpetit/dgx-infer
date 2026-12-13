"""Starlette app: routes, auth, /health, engine lifespan."""
import contextlib
import hmac
import logging
import time

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from server import anthropic_api, openai_api, responses_api
from server.model_select import make_engine_host, make_fake_host, make_template, make_tok


def authorized(scope, cfg):
    """True when no API key is configured or the request carries it (x-api-key, or Authorization: Bearer)."""
    if not cfg.api_key:
        return True
    h = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
    got = h.get("x-api-key") or ""
    auth = h.get("authorization") or ""
    if not got and auth.lower().startswith("bearer "):
        got = auth[7:].strip()
    return hmac.compare_digest(got.encode(), cfg.api_key.encode())


class Auth:
    """Pure ASGI middleware (BaseHTTPMiddleware would interfere with streaming and disconnect detection).
    H1/C7: guards /v1/* and /dgxi/*; the key is checked BEFORE readiness, so an unauthenticated caller learns nothing about
    the engine's state. /health stays open (the compose healthcheck has no key) and is generic without the key."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope["path"] if scope["type"] == "http" else ""
        v1 = path.startswith("/v1/")
        if not (v1 or path.startswith("/dgxi/")):
            return await self.app(scope, receive, send)
        st = scope["app"].state
        ant = path.startswith("/v1/messages")
        resp = None
        if not authorized(scope, st.cfg):
            resp = (anthropic_api.ant_error(401, "invalid x-api-key", "authentication_error") if ant else
                    openai_api.oai_error(401, "invalid API key", "authentication_error", code="invalid_api_key"))
        elif v1 and not st.host.ready:
            if st.host.error is not None:  # the details are in the server log (EngineHost logs the exception)
                msg = "the engine failed to load; see the server log"
            else:
                msg = "loading"
            if ant:
                resp = anthropic_api.ant_error(529 if st.host.error is None else 500, msg,
                                               "overloaded_error" if st.host.error is None else "api_error")
            else:
                resp = openai_api.oai_error(503 if st.host.error is None else 500, msg,
                                              "overloaded_error" if st.host.error is None else "server_error")  # review 4 (L10)
        if resp is not None:
            return await resp(scope, receive, send)
        return await self.app(scope, receive, send)


async def health(request):
    """Open without a key (compose healthcheck): status only. A request with a valid key (or a server without one) also gets
    the load error / elapsed time."""
    h = request.app.state.host
    detail = authorized(request.scope, request.app.state.cfg)
    if h.ready:
        return JSONResponse({"status": "ok"})
    if h.error:
        return JSONResponse({"status": "error", **({"error": h.error} if detail else {})}, status_code=500)
    return JSONResponse({"status": "loading", **({"elapsed_s": round(time.time() - h.t0)} if detail else {})}, status_code=503)


async def cache_stats(request):
    """7.3: prefix cache counters (entries, bytes, hits, ...)."""
    return JSONResponse(request.app.state.host.cache_stats())


async def ngram_stats(request):
    """PLE n-gram table placement and the sidecar reader's counters (mode, hit rate, reads, timings, errors)."""
    h = request.app.state.host
    return JSONResponse(h.ngram_stats() if hasattr(h, "ngram_stats") else {"mode": 0, "mode_name": "resident"})


# ---- Q9 concurrency: /dgxi/slots = the slots (capacity, busy, rows) and the batched-cycle counters of the q4m engine; {} for engines without slots
async def slots_stats(request):
    h = request.app.state.host
    return JSONResponse(h.slots_stats() if hasattr(h, "slots_stats") else {})
# ---- end Q9


def build_app(cfg, host=None, tok=None, template=None):
    tok = tok or make_tok(cfg.model)  # model_type of config.json picks the tokenizer / template / engine (server/model_select.py)
    template = template or make_template(cfg.model, tok)
    if host is None:
        if cfg.fake:
            host = make_fake_host(cfg, template, tok)
        else:
            host = make_engine_host(cfg, template)
    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/v1/models", openai_api.models, methods=["GET"]),
        Route("/dgxi/cache", cache_stats, methods=["GET"]),
        Route("/dgxi/ngram", ngram_stats, methods=["GET"]),
        Route("/dgxi/slots", slots_stats, methods=["GET"]),  # Q9
        Route("/v1/chat/completions", openai_api.chat_completions, methods=["POST"]),
        Route("/v1/completions", openai_api.completions, methods=["POST"]),
        Route("/v1/messages", anthropic_api.messages, methods=["POST"]),
        Route("/v1/messages/count_tokens", anthropic_api.count_tokens, methods=["POST"]),
    ]
    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        # 7.4: uvicorn handles SIGTERM / SIGINT (docker stop): it stops accepting, lets open responses end, then runs this.
        logging.getLogger("dgxi").info("shutdown")
        if hasattr(app.state.host, "shutdown"):
            app.state.host.shutdown()

    routes.append(Route("/v1/responses", responses_api.responses, methods=["POST"]))
    app = Starlette(routes=routes, middleware=[Middleware(Auth)], lifespan=lifespan)
    app.state.cfg = cfg
    app.state.tok = tok
    app.state.template = template
    app.state.host = host
    app.state.t0 = int(time.time())
    return app
