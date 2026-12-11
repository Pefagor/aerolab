# AeroLab

Интерактивный 2D/3D-симулятор аэродинамики с выбором физических моделей и двумя режимами работы: **«Песочница»** (визуализация в реальном времени) и **«Инженерный расчёт»** (физические единицы СИ, силы, сходимость и экспорт данных).

## Архитектура

- **Backend:** Python 3.12 (`uv`) + Taichi (GPU: Apple Metal / CUDA / Vulkan) + FastAPI (Binary WebSocket + REST)
- **Frontend:** React 19 + TypeScript + Vite + Tailwind CSS v4 + 2D Canvas / Three.js
- **Подробный план:** [docs/implementation_plan.md](docs/implementation_plan.md)

## Быстрый старт (macOS Apple Silicon / Linux)

### 1. Установка зависимостей (один раз)
```bash
# Backend (важно: Python 3.12 для готовых сборок Taichi под Apple Metal)
uv sync --directory backend --python /opt/homebrew/bin/python3.12

# Frontend
npm --prefix frontend install
npm --prefix frontend run build
```

### 2. Запуск одной командой
```bash
python3 run.py
```
*(Скрипт автоматически переключится на `backend/.venv/bin/python` (Python 3.12), поднимет сервер на Apple Metal GPU и откроет интерфейс в браузере. Если порт `8000` занят, укажите другой, например `python3 run.py --port 8090`.)*

### 3. Режим разработки (hot reload) и тесты
```bash
# Dev-режим (FastAPI reload + Vite dev server на :5173)
python3 run.py --dev

# Автотесты бэкенда (Apple Metal GPU / CPU)
AEROLAB_ARCH=metal backend/.venv/bin/pytest backend/tests
AEROLAB_ARCH=cpu backend/.venv/bin/pytest backend/tests
```

## Запланированные физические методы

- **2D / 3D LBM (D2Q9 / D3Q19)** — метод решёточных уравнений Больцмана (BGK + модель турбулентности Smagorinsky LES)
- **2D / 3D Stable Fluids** — полулагранжев Навье–Стокс с проекцией давления для стабильной песочницы
- **2D Панельный метод** — быстрый бессеточный расчёт профилей крыльев (`Cp`, `Cl`)

## Дорожная карта

- [x] Этап 1: Каркас проекта и проверка связки Taichi (Apple Metal GPU) → Binary WebSocket → Web UI
- [x] Этап 2: 2D-аэротруба на LBM (D2Q9) + режим «Песочница» (кисть, профили NACA, цветовые карты, дымовые струи)
- [x] Этап 3: Выбор физических методов в 2D (LBM BGK, LBM + Smagorinsky LES, 2D Stable Fluids, 2D Панельный метод с `Cp(x/c)` и `Cl`)
- [x] Этап 4: Режим «Инженерный расчёт» (единицы СИ, `Cd`/`Cl`/`L/D`/`St`, графики сходимости, зонд в СИ, экспорт CSV/JSON/PNG, валидация `Re = 100` и `NACA 0012`)
- [x] Этап 5: 3D-солверы на GPU (LBM D3Q19 + LES, Stable Fluids 3D, ортогональные срезы XY/XZ/YZ, Q-критерий, 3D-частицы/streamlines и 3D-силы `Cd`/`Cl`/`Cs`)
- [x] Этап 6: 3D-интерфейс (Three.js с орбитальной камерой, подвижными срезами, 3D-частицами и streamlines), импорт `.stl`/`.obj` (`trimesh`), пресет «Ракета», pitch/yaw/roll и экспорт VTK (`.vti`) для ParaView
- [ ] Этап 7: Полировка, сохранение сцен и финальная документация
