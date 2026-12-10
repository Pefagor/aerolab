#!/usr/bin/env python3
"""Single-command launcher for AeroLab (Backend + Web UI).

Automatically re-executes inside ``backend/.venv/bin/python`` (Python 3.12 with
Taichi GPU) if launched via another Python interpreter such as system Python 3.14.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"
VENV_PYTHON = BACKEND_DIR / ".venv" / "bin" / "python"


def ensure_venv_python() -> None:
    """Re-exec with backend/.venv Python 3.12 if currently running outside it."""
    if not VENV_PYTHON.is_file():
        return
    if Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), __file__, *sys.argv[1:]])


def ensure_frontend_built() -> None:
    """Build frontend bundle if dist/index.html is not yet present."""
    dist_index = FRONTEND_DIR / "dist" / "index.html"
    if dist_index.is_file():
        return
    print("[AeroLab] Frontend dist not found — running `npm run build`...")
    subprocess.run(["npm", "run", "build"], cwd=FRONTEND_DIR, check=True)


def open_browser_later(url: str, delay_s: float = 1.4) -> None:
    def _open() -> None:
        time.sleep(delay_s)
        webbrowser.open(url)

    threading.Thread(target=_open, daemon=True).start()


def main() -> None:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Launch AeroLab simulation server and UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--arch",
        choices=["auto", "metal", "cuda", "vulkan", "cpu"],
        default=None,
        help="Override Taichi compute backend (default: auto / Apple Metal on macOS)",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Run backend with reload + Vite dev server on port 5173",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser tab",
    )
    args = parser.parse_args()

    if args.arch:
        os.environ["AEROLAB_ARCH"] = args.arch

    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    vite_proc: subprocess.Popen[bytes] | None = None
    try:
        if args.dev:
            vite_proc = subprocess.Popen(["npm", "run", "dev"], cwd=FRONTEND_DIR)
            target_url = "http://localhost:5173"
        else:
            ensure_frontend_built()
            target_url = f"http://{args.host}:{args.port}"

        if not args.no_browser:
            open_browser_later(target_url)

        import uvicorn

        print(f"[AeroLab] Starting server at {target_url}")
        uvicorn.run(
            "app.main:app",
            host=args.host,
            port=args.port,
            reload=args.dev,
            reload_dirs=[str(BACKEND_DIR / "app")] if args.dev else None,
        )
    finally:
        if vite_proc is not None and vite_proc.poll() is None:
            vite_proc.terminate()
            vite_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
