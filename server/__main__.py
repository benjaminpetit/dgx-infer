import logging

import uvicorn

from server.app import build_app
from server.config import parse_args


def main():
    cfg = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # H1/C12: open SSE connections must not keep uvicorn from running the lifespan shutdown (host.shutdown()) until
    # `docker stop` escalates to SIGKILL: 15 s is below compose's stop_grace_period (60 s)
    uvicorn.run(build_app(cfg), host=cfg.host, port=cfg.port, log_level="info", timeout_keep_alive=30,
                timeout_graceful_shutdown=15)


if __name__ == "__main__":
    main()
