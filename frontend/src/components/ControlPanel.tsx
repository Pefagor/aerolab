import type {
  ColormapId,
  RuntimeInfo,
  SessionState,
  SolverInfo,
  TelemetryMessage,
} from "../api/types";
import { COLORMAP_LIST } from "../viewport2d/colormaps";

const GRID_PRESETS: Array<{ label: string; width: number; height: number }> = [
  { label: "256×128", width: 256, height: 128 },
  { label: "384×192", width: 384, height: 192 },
  { label: "512×256", width: 512, height: 256 },
];

interface ControlPanelProps {
  solver: SolverInfo | null;
  runtime: RuntimeInfo | null;
  sessionState: SessionState;
  telemetry: TelemetryMessage | null;
  colormapId: ColormapId;
  smoothRendering: boolean;
  showObstacle: boolean;
  onSelectField: (fieldName: string) => void;
  onSelectColormap: (id: ColormapId) => void;
  onResize: (width: number, height: number) => void;
  onParamChange: (patch: Record<string, number | boolean | string>) => void;
  onToggleSmooth: (val: boolean) => void;
  onToggleObstacle: (val: boolean) => void;
}

function SectionHeading({
  title,
  note,
}: {
  title: string;
  note?: string;
}) {
  return (
    <div className="mb-2 flex items-baseline justify-between">
      <h2
        className="text-[11px] font-semibold uppercase tracking-wide"
        style={{ color: "var(--text-secondary)" }}
      >
        {title}
      </h2>
      {note && (
        <span className="text-[10px]" style={{ color: "var(--text-muted)" }}>
          {note}
        </span>
      )}
    </div>
  );
}

export function ControlPanel({
  solver,
  runtime,
  sessionState,
  telemetry,
  colormapId,
  smoothRendering,
  showObstacle,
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
    <aside
      className="flex w-full shrink-0 flex-col overflow-y-auto border-t lg:w-72 lg:border-t-0 lg:border-l"
      style={{
        backgroundColor: "var(--bg-panel)",
        borderColor: "var(--border)",
      }}
    >
      {/* 1. Scalar Field */}
      <section
        className="border-b px-3.5 py-3"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title="Поле визуализации" />
        <div className="flex flex-col gap-1">
          {(solver?.fields ?? []).map((field) => {
            const active = sessionState.active_field === field.name;
            return (
              <button
                key={field.name}
                type="button"
                onClick={() => onSelectField(field.name)}
                className="flex items-center justify-between rounded-[3px] border px-2.5 py-1.5 text-left text-[12px] transition-colors"
                style={{
                  backgroundColor: active
                    ? "var(--bg-control-active)"
                    : "var(--bg-control)",
                  borderColor: active ? "var(--accent)" : "var(--border)",
                  color: "var(--text-primary)",
                  fontWeight: active ? 600 : 400,
                }}
              >
                <span>{field.label}</span>
                <span
                  className="font-mono-tabular text-[11px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  {field.units}
                </span>
              </button>
            );
          })}
        </div>
      </section>

      {/* 2. Colormap */}
      <section
        className="border-b px-3.5 py-3"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title="Цветовая шкала" note="Client LUT" />
        <div className="flex flex-col gap-1">
          {COLORMAP_LIST.map((cmap) => {
            const active = colormapId === cmap.id;
            return (
              <button
                key={cmap.id}
                type="button"
                onClick={() => onSelectColormap(cmap.id)}
                className="flex items-center gap-2.5 rounded-[3px] border px-2 py-1 text-[12px] transition-colors"
                style={{
                  backgroundColor: active
                    ? "var(--bg-control-active)"
                    : "var(--bg-control)",
                  borderColor: active ? "var(--accent)" : "var(--border)",
                  color: "var(--text-primary)",
                  fontWeight: active ? 600 : 400,
                }}
              >
                <span
                  className="h-2.5 w-14 shrink-0 rounded-[1px] border"
                  style={{
                    background: cmap.cssGradient,
                    borderColor: "rgba(0,0,0,0.18)",
                  }}
                />
                <span>{cmap.label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* 3. Mesh & Display */}
      <section
        className="border-b px-3.5 py-3"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title="Расчётная сетка" />
        <div
          className="grid grid-cols-3 overflow-hidden rounded-[3px] border"
          style={{ borderColor: "var(--border)" }}
        >
          {GRID_PRESETS.map((preset, idx) => {
            const active =
              preset.width === activeWidth && preset.height === activeHeight;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => onResize(preset.width, preset.height)}
                className="font-mono-tabular py-1.5 text-[11px] transition-colors"
                style={{
                  backgroundColor: active
                    ? "var(--accent)"
                    : "var(--bg-control)",
                  color: active ? "var(--accent-text)" : "var(--text-primary)",
                  borderLeft: idx > 0 ? "1px solid var(--border)" : "none",
                  fontWeight: active ? 600 : 400,
                }}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div
          className="mt-2.5 flex flex-col gap-1.5 text-[12px]"
          style={{ color: "var(--text-primary)" }}
        >
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={smoothRendering}
              onChange={(e) => onToggleSmooth(e.target.checked)}
              style={{ accentColor: "var(--accent)" }}
            />
            <span>Билинейная интерполяция</span>
          </label>
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={showObstacle}
              onChange={(e) => onToggleObstacle(e.target.checked)}
              style={{ accentColor: "var(--accent)" }}
            />
            <span>Отображать маску тела</span>
          </label>
        </div>
      </section>

      {/* 4. Flow Parameters */}
      <section
        className="border-b px-3.5 py-3"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title="Параметры потока" />
        <div className="flex flex-col gap-2.5">
          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>Скорость U∞</span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {Number(params.flow_speed).toFixed(1)} м/с
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={2}
              max={35}
              step={0.5}
              value={Number(params.flow_speed)}
              onChange={(e) =>
                onParamChange({ flow_speed: parseFloat(e.target.value) })
              }
            />
          </label>

          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>
                Интенсивность вихрей
              </span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {Number(params.vortex_strength).toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={0}
              max={2.2}
              step={0.05}
              value={Number(params.vortex_strength)}
              onChange={(e) =>
                onParamChange({ vortex_strength: parseFloat(e.target.value) })
              }
            />
          </label>

          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>
                Частота схода вихрей
              </span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {Number(params.shedding_freq).toFixed(2)} Гц
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={0.4}
              max={3.0}
              step={0.05}
              value={Number(params.shedding_freq)}
              onChange={(e) =>
                onParamChange({ shedding_freq: parseFloat(e.target.value) })
              }
            />
          </label>

          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>
                Радиус цилиндра
              </span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {(Number(params.radius_ratio) * 100).toFixed(1)}%
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={0.06}
              max={0.22}
              step={0.005}
              value={Number(params.radius_ratio)}
              onChange={(e) =>
                onParamChange({ radius_ratio: parseFloat(e.target.value) })
              }
            />
          </label>

          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>
                Частота кадров (лимит)
              </span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {sessionState.target_fps} FPS
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={15}
              max={90}
              step={5}
              value={sessionState.target_fps}
              onChange={(e) =>
                onParamChange({ target_fps: parseInt(e.target.value, 10) })
              }
            />
          </label>
        </div>
      </section>

      {/* 5. Compact Key-Value Diagnostics Table */}
      <section className="px-3.5 py-3">
        <SectionHeading title="Диагностика" />
        <table className="font-mono-tabular w-full border-collapse text-[11px]">
          <tbody>
            {[
              ["Солвер", solver?.name ?? "—"],
              ["Бэкенд", runtime ? runtime.arch.toUpperCase() : "—"],
              ["Taichi", runtime ? `v${runtime.taichi_version}` : "—"],
              [
                "Размер кадра",
                telemetry ? `${(telemetry.frame_bytes / 1024).toFixed(1)} КБ` : "—",
              ],
              [
                "Кодирование",
                telemetry ? `${telemetry.encode_ms.toFixed(2)} мс` : "—",
              ],
              [
                "Дин. напор q",
                telemetry?.metrics?.dynamic_pressure_pa !== undefined
                  ? `${telemetry.metrics.dynamic_pressure_pa.toFixed(1)} Па`
                  : "—",
              ],
            ].map(([label, value]) => (
              <tr
                key={label}
                className="border-b last:border-b-0"
                style={{ borderColor: "var(--border-subtle)" }}
              >
                <td
                  className="py-1 pr-2"
                  style={{ color: "var(--text-muted)" }}
                >
                  {label}
                </td>
                <td
                  className="py-1 text-right font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  {value}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </aside>
  );
}
