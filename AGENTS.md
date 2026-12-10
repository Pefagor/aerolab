# AeroLab — Project Guidelines

## Architecture & Stack
- **Backend:** Python 3.12 (`uv` venv at `backend/.venv`), Taichi 1.7+ (Apple Metal GPU), FastAPI, Uvicorn, NumPy, Pydantic.
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, 2D Canvas (Stage 1–4), Three.js (Stage 6+).
- **Full roadmap:** see `docs/implementation_plan.md`.

## Critical Environment & Implementation Rules
1. **Always use Python 3.12 (`backend/.venv/bin/python`), never system Python 3.14**, because Taichi prebuilt Apple Silicon Metal wheels support `<=3.12`.
2. **Never put `from __future__ import annotations` in files defining `@ti.kernel` or `@ti.func`** — Taichi inspects live type objects in kernel signatures and fails on stringified PEP 563 annotations.
3. **Taichi GPU backend & tests:**
   - Default runtime selects Apple Metal (`arch=metal`) on macOS `arm64`.
   - Set `AEROLAB_ARCH=cpu` for headless/sandboxed unit tests (`pytest`).
   - Verify real Metal GPU execution with `AEROLAB_ARCH=metal`.
4. **Coordinate & array layout convention:**
   - Physics uses right-handed Cartesian `(i: left→right, j: bottom→top)`.
   - Exported 2D arrays (`get_field`, `get_obstacle_mask`) are C-contiguous row-major `(height, width)` with row `0` = top (`j = height - 1`) for direct Canvas rendering.
5. **Solver contract:** Every physical solver implements `BaseSolver` (`backend/app/solvers/base.py`).
6. **Binary WebSocket framing (`backend/app/protocol.py` & `frontend/src/api/wsClient.ts`):**
   - 40-byte little-endian header (`magic=0x4F524541` `"AERO"`, `version=1`, `frame_type`, `width`, `height`, `step`, `field_id`, `min_val`, `max_val`, `compute_ms`, `seq`) followed by raw `uint8` / `float32` payload.
   - Colormaps are always applied client-side via 256-entry RGBA LUTs.

## Common Commands
- **Run app (single command):** `python3 run.py` (auto-switches to `backend/.venv/bin/python`)
- **Dev mode (hot reload):** `python3 run.py --dev`
- **Backend tests (CPU):** `AEROLAB_ARCH=cpu backend/.venv/bin/pytest backend/tests`
- **Backend tests (Metal GPU):** `AEROLAB_ARCH=metal backend/.venv/bin/pytest backend/tests`
- **Frontend build:** `npm --prefix frontend run build`
