"""
Launcher for Opsis Studio (`src/studio/run.py`).
Automatically finds a free TCP port starting at 8065 (avoiding collisions with
Praxis Studio on 8055), launches the browser, and serves the FastAPI backend.
"""

import os
import socket
import sys
import threading
import time
import webbrowser
import uvicorn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def find_available_port(start_port: int = 8065, max_attempts: int = 100) -> int:
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.15)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bind_sock:
                        bind_sock.bind(("127.0.0.1", port))
                        return port
                except OSError:
                    continue
    return start_port


def open_browser_delayed(url: str, delay_sec: float = 1.0):
    def _open():
        time.sleep(delay_sec)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    threading.Thread(target=_open, daemon=True).start()


def main():
    preferred_port = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8065
    port = find_available_port(start_port=preferred_port)
    url = f"http://127.0.0.1:{port}"
    print("=" * 68, flush=True)
    print("  OPSIS STUDIO — Monocular Video-to-3D Object Discovery & Scanner", flush=True)
    print("=" * 68, flush=True)
    print(f"  * Local Web Studio URL : {url}", flush=True)
    print(f"  * 3D Reconstruction    : Hunyuan3D-2mini (SF3D fallback) + Multi-View Bake", flush=True)
    print(f"  * Press Ctrl+C to stop.", flush=True)
    print("=" * 68, flush=True)
    open_browser_delayed(url)
    uvicorn.run("src.studio.server:app", host="127.0.0.1", port=port, log_level="info", reload=True, reload_dirs=["src/studio"])


if __name__ == "__main__":
    main()
