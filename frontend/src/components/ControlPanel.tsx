import { Pause, Play, RotateCcw, Sliders, StepForward } from "lucide-react";
import type {
  ColormapId,
  RuntimeInfo,
  SessionState,
  SolverInfo,
  TelemetryMessage,
} from "../api/types";
import { COLORMAP_LIST } from "../viewport2d/colormaps";

const GRID_PRESETS: Array<{ label: string; width: number; height: number }> = [
  { label: "256 × 128", width: 256, height: 128 },
  { label: "384 × 192", width: 384, height: 192 },
  { label: "512 × 256", width: 512, height: 256 },
];

interface ControlPanelProps {
  solver: SolverInfo | null;
  runtime: RuntimeInfo | null;
  sessionState: SessionState;
  telemetry: TelemetryMessage | null;
  colormapId: ColormapId;
  smoothRendering: boolean;
  showObstacle: boolean;
  onTogglePause: () => void;
  onStepOnce: () => void;
  onReset: () => void;
  onSelectField: (fieldName: string) => void;
  onSelectColormap: (id: ColormapId) => void;
  onResize: (width: number, height: number) => void;
  onParamChange: (patch: Record<string, number | boolean | string>) => void;
  onToggleSmooth: (val: boolean) => void;
  onToggleObstacle: (val: boolean) => void;
}

export function ControlPanel({
  solver,
  runtime,
  sessionState,
  telemetry,
  colormapId,
  smoothRendering,
  showObstacle,
  onTogglePause,
  onStepOnce,
  onReset,
  onSelectField,
  onSelectColormap,
  onResize,
  onParamChange,
  onToggleSmooth,
  onToggleObstacle,
}: ControlPanelProps) {
  const { params } = sessionState;
  const activeWidth = solver?.width ?? 384;
  const activeHeight = solver?.height ?? 192;

  return (
    <aside className="flex w-full shrink-0 flex-col gap-5 overflow-y-auto border-t border-slate-800/90 bg-slate-950/95 p-4 lg:w-84 lg:border-t-0 lg:border-l">
      {/* Playback Controls */}
      <section className="flex flex-col gap-2.5">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Управление потоком
          </h2>
          <span className="font-mono text-[11px] text-slate-500">
            Шаг #{telemetry?.step ?? 0}
          </span>
        </div>

        <div className="grid grid-cols-3 gap-2">
          <button
            type="button"
            onClick={onTogglePause}
            className={`flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
              sessionState.paused
                ? "bg-sky-500 text-slate-950 hover:bg-sky-400"
                : "bg-slate-800 text-slate-100 hover:bg-slate-700"
            }`}
          >
            {sessionState.paused ? (
              <>
                <Play className="h-3.5 w-3.5" /> Старт
              </>
            ) : (
              <>
                <Pause className="h-3.5 w-3.5" /> Пауза
              </>
            )}
          </button>

          <button
            type="button"
            onClick={onStepOnce}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-700 hover:bg-slate-800"
            title="Сделать один шаг симуляции"
          >
            <StepForward className="h-3.5 w-3.5" /> Шаг
          </button>

          <button
            type="button"
            onClick={onReset}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-700 hover:bg-slate-800"
            title="Сбросить время и поле"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Сброс
          </button>
        </div>
      </section>

      {/* Field Selector */}
      <section className="flex flex-col gap-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Отображаемое поле
        </h2>
        <div className="grid grid-cols-1 gap-1.5">
          {(solver?.fields ?? []).map((field) => {
            const active = sessionState.active_field === field.name;
            return (
              <button
                key={field.name}
                type="button"
                onClick={() => onSelectField(field.name)}
                className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
                  active
                    ? "border-sky-500/60 bg-sky-500/15 text-sky-100"
                    : "border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700 hover:bg-slate-900"
                }`}
              >
                <span className="font-medium">{field.label}</span>
                <span className="font-mono text-[11px] text-slate-400">
                  {field.units}
                </span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Client-Side Colormap Selector */}
      <section className="flex flex-col gap-2">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Цветовая палитра (Client LUT)
          </h2>
          <span className="text-[10px] text-slate-500">мгновенно на паузе</span>
        </div>
        <div className="grid grid-cols-1 gap-1.5">
          {COLORMAP_LIST.map((cmap) => {
            const active = colormapId === cmap.id;
            return (
              <button
                key={cmap.id}
                type="button"
                onClick={() => onSelectColormap(cmap.id)}
                className={`flex items-center gap-3 rounded-lg border px-2.5 py-1.5 text-xs transition ${
                  active
                    ? "border-sky-500/60 bg-sky-500/10 text-slate-100"
                    : "border-slate-800/80 bg-slate-900/40 text-slate-300 hover:border-slate-700"
                }`}
              >
                <span
                  className="h-3 w-14 shrink-0 rounded-sm ring-1 ring-white/10"
                  style={{ background: cmap.cssGradient }}
                />
                <span className="font-medium">{cmap.label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Grid & Render Options */}
      <section className="flex flex-col gap-2.5">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Сетка GPU и рендер
        </h2>
        <div className="grid grid-cols-3 gap-1.5">
          {GRID_PRESETS.map((preset) => {
            const active =
              preset.width === activeWidth && preset.height === activeHeight;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => onResize(preset.width, preset.height)}
                className={`rounded-lg border px-2 py-1.5 font-mono text-[11px] transition ${
                  active
                    ? "border-sky-500/60 bg-sky-500/15 text-sky-200"
                    : "border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between gap-2 pt-1 text-xs text-slate-300">
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={smoothRendering}
              onChange={(e) => onToggleSmooth(e.target.checked)}
              className="rounded border-slate-700 bg-slate-900"
            />
            <span>Сглаживание</span>
          </label>
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={showObstacle}
              onChange={(e) => onToggleObstacle(e.target.checked)}
              className="rounded border-slate-700 bg-slate-900"
            />
            <span>Маска тела</span>
          </label>
        </div>
      </section>

      {/* Flow Parameters */}
      <section className="flex flex-col gap-3">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Sliders className="h-3.5 w-3.5" />
          <h2>Параметры тестового потока</h2>
        </div>

        <label className="flex flex-col gap-1 text-xs">
          <div className="flex justify-between text-slate-300">
            <span>Скорость ветра U∞</span>
            <span className="font-mono text-sky-300">
              {Number(params.flow_speed).toFixed(1)} м/с
            </span>
          </div>
          <input
            type="range"
            min={2}
            max={35}
            step={0.5}
            value={Number(params.flow_speed)}
            onChange={(e) =>
              onParamChange({ flow_speed: parseFloat(e.target.value) })
            }
          />
        </label>

        <label className="flex flex-col gap-1 text-xs">
          <div className="flex justify-between text-slate-300">
            <span>Интенсивность вихрей</span>
            <span className="font-mono text-sky-300">
              {Number(params.vortex_strength).toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={2.2}
            step={0.05}
            value={Number(params.vortex_strength)}
            onChange={(e) =>
              onParamChange({ vortex_strength: parseFloat(e.target.value) })
            }
          />
        </label>

        <label className="flex flex-col gap-1 text-xs">
          <div className="flex justify-between text-slate-300">
            <span>Частота схода вихрей</span>
            <span className="font-mono text-sky-300">
              {Number(params.shedding_freq).toFixed(2)} Гц
            </span>
          </div>
          <input
            type="range"
            min={0.4}
            max={3.0}
            step={0.05}
            value={Number(params.shedding_freq)}
            onChange={(e) =>
              onParamChange({ shedding_freq: parseFloat(e.target.value) })
            }
          />
        </label>

        <label className="flex flex-col gap-1 text-xs">
          <div className="flex justify-between text-slate-300">
            <span>Радиус цилиндра</span>
            <span className="font-mono text-sky-300">
              {(Number(params.radius_ratio) * 100).toFixed(1)}%
            </span>
          </div>
          <input
            type="range"
            min={0.06}
            max={0.22}
            step={0.005}
            value={Number(params.radius_ratio)}
            onChange={(e) =>
              onParamChange({ radius_ratio: parseFloat(e.target.value) })
            }
          />
        </label>

        <label className="flex flex-col gap-1 text-xs">
          <div className="flex justify-between text-slate-300">
            <span>Целевой FPS сервера</span>
            <span className="font-mono text-sky-300">
              {sessionState.target_fps} FPS
            </span>
          </div>
          <input
            type="range"
            min={15}
            max={90}
            step={5}
            value={sessionState.target_fps}
            onChange={(e) =>
              onParamChange({ target_fps: parseInt(e.target.value, 10) })
            }
          />
        </label>
      </section>

      {/* Diagnostics Card */}
      <section className="mt-auto rounded-xl border border-slate-800/80 bg-slate-900/50 p-3 text-[11px] text-slate-400">
        <div className="mb-1.5 font-semibold text-slate-200">
          {solver?.label ?? "GPU Benchmark"}
        </div>
        <div className="grid grid-cols-2 gap-y-1 font-mono">
          <span>Бэкенд:</span>
          <span className="text-right text-slate-200">
            {runtime?.arch.toUpperCase() ?? "—"}
          </span>
          <span>Taichi:</span>
          <span className="text-right text-slate-200">
            {runtime ? `v${runtime.taichi_version}` : "—"}
          </span>
          <span>Размер кадра:</span>
          <span className="text-right text-slate-200">
            {telemetry ? `${(telemetry.frame_bytes / 1024).toFixed(1)} КБ` : "—"}
          </span>
          <span>Кодирование:</span>
          <span className="text-right text-slate-200">
            {telemetry ? `${telemetry.encode_ms.toFixed(2)} мс` : "—"}
          </span>
          <span>Дин. давление q:</span>
          <span className="text-right text-slate-200">
            {telemetry?.metrics?.dynamic_pressure_pa !== undefined
              ? `${telemetry.metrics.dynamic_pressure_pa.toFixed(1)} Па`
              : "—"}
          </span>
        </div>
      </section>
    </aside>
  );
}
