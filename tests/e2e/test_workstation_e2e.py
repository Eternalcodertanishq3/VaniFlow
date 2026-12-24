"""
Playwright E2E smoke test for the built VaaniFlow React workstation SPA.

Skipped automatically when Playwright is not installed (`pip install -e ".[e2e]"`).
Runs strictly against a local isolated FastAPI TestClient/uvicorn instance on loopback
with zero external network requests.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_workstation_spa_loads_offline_with_zero_console_errors(tmp_path: Path):
    pw = pytest.importorskip("playwright.sync_api")
    uvicorn = pytest.importorskip("uvicorn")

    from api.main import create_app
    from vaaniflow.config import Settings

    dist_index = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist" / "index.html"
    if not dist_index.is_file():
        pytest.skip("frontend/dist/index.html not built yet")

    port = _free_port()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="e2e-test-key",
        OFFLINE_MODE=True,
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'e2e.db').as_posix()}",
        ALLOWED_HOSTS="127.0.0.1,localhost",
        CORS_ORIGINS=f"http://127.0.0.1:{port}",
    )
    app = create_app(cfg)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        deadline = time.monotonic() + 10.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started, "E2E server failed to start"

        console_errors: list[str] = []
        external_requests: list[str] = []
        with pw.sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "request",
                lambda req: (
                    external_requests.append(req.url)
                    if req.url.startswith("http") and f"127.0.0.1:{port}" not in req.url
                    else None
                ),
            )
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            assert page.locator("main").count() >= 1
            assert page.locator("h1").count() >= 1
            browser.close()

        assert console_errors == []
        assert external_requests == []
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
