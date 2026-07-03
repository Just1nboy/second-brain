"""Second Brain as a native desktop app.

Starts the Streamlit engine invisibly on a free localhost port, then shows it
in its own native window (Edge WebView2 on Windows). Closing the window shuts
the engine down.

Run with:  python desktop.py        (or double-click "Second Brain.bat")
Self-test: python desktop.py --smoke   starts and stops the engine, no window.
"""

import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

WINDOW_TITLE = "Second Brain"
WINDOW_SIZE = (1280, 850)
MIN_SIZE = (900, 600)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_until_ready(url: str, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except OSError:
            time.sleep(0.3)
    return False


def _start_engine(port: int) -> subprocess.Popen:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(APP_DIR / "app.py"),
            "--server.port", str(port),
            "--server.address", "127.0.0.1",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=str(APP_DIR),
        creationflags=flags,
    )


def main() -> int:
    smoke_test = "--smoke" in sys.argv
    auto_close = None
    if "--auto-close" in sys.argv:
        auto_close = float(sys.argv[sys.argv.index("--auto-close") + 1])

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    engine = _start_engine(port)
    try:
        if not _wait_until_ready(f"{url}/_stcore/health"):
            print("Second Brain engine failed to start.", file=sys.stderr)
            return 1
        print(f"Second Brain engine ready at {url}")
        if smoke_test:
            return 0

        import webview

        window = webview.create_window(
            WINDOW_TITLE, url,
            width=WINDOW_SIZE[0], height=WINDOW_SIZE[1], min_size=MIN_SIZE,
        )
        if auto_close:
            def _close_later():
                time.sleep(auto_close)
                window.destroy()

            threading.Thread(target=_close_later, daemon=True).start()
        webview.start()  # blocks until the window is closed
    finally:
        engine.terminate()
        try:
            engine.wait(timeout=5)
        except subprocess.TimeoutExpired:
            engine.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
