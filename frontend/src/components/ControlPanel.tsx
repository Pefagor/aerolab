import { useState } from "react";
import type {
  ColormapId,
  PresetId,
  RuntimeInfo,
  SessionState,
  SolverInfo,
  TelemetryMessage,
} from "../api/types";
import type { PresetUpdatePayload } from "../api/wsClient";
import { COLORMAP_LIST } from "../viewport2d/colormaps";

const GRID_PRESETS: Array<{ label: string; width: number; height: number }> = [
  { label: "256×128", width: 256, height: 128 },
  { label: "384×192", width: 384, height: 192 },
  { label: "512×256", width: 512, height: 256 },
];

const GEOMETRY_PRESETS: Array<{ id: PresetId; label: string }> = [
  { id: "cylinder", label: "Цилиндр" },
  { id: "naca", label: "NACA" },
  { id: "square", label: "Квадрат" },
  { id: "wedge", label: "Клин" },
  { id: "empty", label: "Пусто" },
];

const NACA_QUICK_CODES = ["0012", "2412", "4412", "0018"];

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
  onSelectPreset: (payload: PresetUpdatePayload) => void;
  onResize: (width: number, height: number) => void;
  onParamChange: (patch: Record<string, number | boolean | string>) => void;
  onToggleSmooth: (val: boolean) => void;
  onToggleObstacle: (val: boolean) => void;
}

function SectionHeading({ title, note }: { title: string; note?: string }) {
  return (
    <div className="mb-2 flex items-baseline justify-between">
      <h2
        className="text-[11px] font-semibold uppercase tracking-wide"
        style={{ color: "var(--text-secondary)" }}
      >
        {title}
      </h2>
      {note && (
        <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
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
  onSelectPreset,
  onResize,
  onParamChange,
  onToggleSmooth,
  onToggleObstacle,
}: ControlPanelProps) {
  const { params } = sessionState;
  const activeWidth = solver?.width ?? 384;
  const activeHeight = solver?.height ?? 192;

  const activePreset = (params.preset ?? "cylinder") as PresetId;
  const nacaCode = String(params.naca_code ?? "2412");
  const aoaDeg = Number(params.aoa_deg ?? 0);
  const sizeRatio = Number(params.size_ratio ?? 0.22);

  const uInlet = Number(params.u_inlet ?? 0.085);
  const viscosity = Number(params.viscosity ?? 0.02);
  const smokeLines = Number(params.smoke_lines ?? 9);

  const [customNaca, setCustomNaca] = useState<string>("");

  const applyPresetPatch = (patch: Partial<PresetUpdatePayload>) => {
    onSelectPreset({
      preset: patch.preset ?? activePreset,
      naca_code: patch.naca_code ?? nacaCode,
      aoa_deg: patch.aoa_deg ?? aoaDeg,
      size_ratio: patch.size_ratio ?? sizeRatio,
      reset_flow: patch.reset_flow ?? false,
    });
  };

  const reynolds = telemetry?.metrics?.reynolds;
  const tau = telemetry?.metrics?.tau;
  const maxSpeed = telemetry?.metrics?.max_speed;
  const solidCells = telemetry?.metrics?.solid_cells;

  return (
    <aside
      className="flex w-full shrink-0 flex-col overflow-y-auto border-t lg:w-76 lg:border-t-0 lg:border-l"
      style={{
        backgroundColor: "var(--bg-panel)",
        borderColor: "var(--border)",
      }}
    >
      {/* 1. Scalar Field */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title="Поле визуализации" />
        <div className="grid grid-cols-2 gap-1">
          {(solver?.fields ?? []).map((field) => {
            const active = sessionState.active_field === field.name;
            return (
              <button
                key={field.name}
                type="button"
                onClick={() => onSelectField(field.name)}
                className="flex items-center justify-between rounded-[3px] border px-2 py-1.5 text-left text-[11px] transition-colors"
                style={{
                  backgroundColor: active
                    ? "var(--bg-control-active)"
                    : "var(--bg-control)",
                  borderColor: active ? "var(--accent)" : "var(--border)",
                  color: "var(--text-primary)",
                  fontWeight: active ? 600 : 400,
                }}
              >
                <span className="truncate">{field.label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* 2. Geometry & Airfoil Presets */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title="Геометрия препятствия" />
        <div className="grid grid-cols-3 gap-1">
          {GEOMETRY_PRESETS.map((p) => {
            const active = activePreset === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  const defaultSize = p.id === "naca" ? 0.28 : 0.22;
                  const defaultAoa = p.id === "naca" ? 8.0 : 0.0;
                  applyPresetPatch({
                    preset: p.id,
                    size_ratio: defaultSize,
                    aoa_deg: defaultAoa,
                  });
                }}
                className="rounded-[3px] border px-2 py-1.5 text-[11px] transition-colors"
                style={{
                  backgroundColor: active
                    ? "var(--bg-control-active)"
                    : "var(--bg-control)",
                  borderColor: active ? "var(--accent)" : "var(--border)",
                  color: "var(--text-primary)",
                  fontWeight: active ? 600 : 400,
                }}
              >
                {p.label}
              </button>
            );
          })}
        </div>

        {/* NACA 4-digit selector */}
        {activePreset === "naca" && (
          <div className="mt-2.5 flex flex-col gap-2">
            <div className="flex items-center gap-1">
              {NACA_QUICK_CODES.map((code) => {
                const active = nacaCode === code;
                return (
                  <button
                    key={code}
                    type="button"
                    onClick={() => applyPresetPatch({ naca_code: code })}
                    className="font-mono-tabular flex-1 rounded-[3px] border py-1 text-[11px] transition-colors"
                    style={{
                      backgroundColor: active
                        ? "var(--accent)"
                        : "var(--bg-control)",
                      borderColor: active ? "var(--accent)" : "var(--border)",
                      color: active ? "var(--accent-text)" : "var(--text-primary)",
                      fontWeight: active ? 600 : 400,
                    }}
                  >
                    {code}
                  </button>
                );
              })}
              <input
                type="text"
                maxLength={4}
                placeholder={nacaCode}
                value={customNaca}
                onChange={(e) => {
                  const digits = e.target.value.replace(/\D/g, "").slice(0, 4);
                  setCustomNaca(digits);
                  if (digits.length === 4) {
                    applyPresetPatch({ naca_code: digits });
                  }
                }}
                title="Введите 4-значный код NACA (например 4415)"
                className="font-mono-tabular w-13 rounded-[3px] border px-1.5 py-1 text-center text-[11px]"
                style={{
                  backgroundColor: "var(--bg-control)",
                  borderColor: "var(--border)",
                  color: "var(--text-primary)",
                }}
              />
            </div>
          </div>
        )}

        {/* Angle of Attack / Rotation slider for NACA, Square, Wedge */}
        {(activePreset === "naca" ||
          activePreset === "square" ||
          activePreset === "wedge") && (
          <label className="mt-2.5 flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>
                {activePreset === "naca" ? "Угол атаки α" : "Поворот тела"}
              </span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {aoaDeg > 0 ? `+${aoaDeg.toFixed(1)}°` : `${aoaDeg.toFixed(1)}°`}
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={activePreset === "naca" ? -25 : -45}
              max={activePreset === "naca" ? 25 : 45}
              step={0.5}
              value={aoaDeg}
              onChange={(e) =>
                applyPresetPatch({ aoa_deg: parseFloat(e.target.value) })
              }
            />
          </label>
        )}

        {/* Characteristic Size / Chord slider */}
        {activePreset !== "empty" && (
          <label className="mt-2 flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>
                {activePreset === "naca" ? "Хорда крыла" : "Размер тела"}
              </span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {(sizeRatio * 100).toFixed(0)}%
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={activePreset === "naca" ? 0.16 : 0.1}
              max={activePreset === "naca" ? 0.42 : 0.36}
              step={0.01}
              value={sizeRatio}
              onChange={(e) =>
                applyPresetPatch({ size_ratio: parseFloat(e.target.value) })
              }
            />
          </label>
        )}
      </section>

      {/* 3. LBM Physics Parameters */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading
          title="Параметры потока (LBM)"
          note={reynolds !== undefined ? `Re ≈ ${reynolds.toFixed(0)}` : undefined}
        />
        <div className="flex flex-col gap-2">
          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>Скорость входа u₀</span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {uInlet.toFixed(3)} lu/ts
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={0.02}
              max={0.13}
              step={0.005}
              value={uInlet}
              onChange={(e) =>
                onParamChange({ u_inlet: parseFloat(e.target.value) })
              }
            />
          </label>

          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>Вязкость ν</span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {viscosity.toFixed(4)}
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={0.006}
              max={0.06}
              step={0.001}
              value={viscosity}
              onChange={(e) =>
                onParamChange({ viscosity: parseFloat(e.target.value) })
              }
            />
          </label>

          <label className="flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>Шагов LBM / кадр</span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {sessionState.substeps}
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={1}
              max={24}
              step={1}
              value={sessionState.substeps}
              onChange={(e) =>
                onParamChange({ substeps: parseInt(e.target.value, 10) })
              }
            />
          </label>

          {sessionState.active_field === "smoke" && (
            <label className="flex flex-col gap-0.5 text-[12px]">
              <div className="flex items-baseline justify-between">
                <span style={{ color: "var(--text-secondary)" }}>Струй дыма</span>
                <span
                  className="font-mono-tabular font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  {smokeLines}
                </span>
              </div>
              <input
                type="range"
                className="sci-slider"
                min={3}
                max={15}
                step={2}
                value={smokeLines}
                onChange={(e) =>
                  onParamChange({ smoke_lines: parseInt(e.target.value, 10) })
                }
              />
            </label>
          )}
        </div>
      </section>

      {/* 4. Client Colormap */}
      <section
        className="border-b px-3.5 py-2.5"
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
                className="flex items-center gap-2.5 rounded-[3px] border px-2 py-1 text-[11px] transition-colors"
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

      {/* 5. Mesh & Display */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title="Сетка и отображение" />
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
                className="font-mono-tabular py-1 text-[11px] transition-colors"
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
          className="mt-2 flex flex-col gap-1 text-[11px]"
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

      {/* 6. LBM Diagnostics Table */}
      <section className="px-3.5 py-2.5">
        <SectionHeading title="Диагностика LBM" />
        <table className="font-mono-tabular w-full border-collapse text-[11px]">
          <tbody>
            {[
              ["Бэкенд", runtime ? `${runtime.arch.toUpperCase()} (Taichi ${runtime.taichi_version})` : "—"],
              ["Релаксация τ", tau !== undefined ? tau.toFixed(4) : "—"],
              ["Макс. |u|", maxSpeed !== undefined ? `${maxSpeed.toFixed(4)} lu/ts` : "—"],
              ["Ячеек тела", solidCells !== undefined ? solidCells.toLocaleString("ru-RU") : "—"],
              [
                "Кадр / Код.",
                telemetry
                  ? `${(telemetry.frame_bytes / 1024).toFixed(0)} КБ / ${telemetry.encode_ms.toFixed(1)} мс`
                  : "—",
              ],
            ].map(([label, value]) => (
              <tr
                key={label}
                className="border-b last:border-b-0"
                style={{ borderColor: "var(--border-subtle)" }}
              >
                <td className="py-1 pr-2" style={{ color: "var(--text-muted)" }}>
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
