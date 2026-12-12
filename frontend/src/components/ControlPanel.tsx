import { useEffect, useRef, useState } from "react";
import { Upload } from "lucide-react";
import type {
  AppMode,
  ColormapId,
  EngineeringConfig,
  EngineeringPayload,
  FluidPresetId,
  Preset3DId,
  PresetId,
  RuntimeInfo,
  SessionState,
  SliceAxis,
  SolverCatalogItem,
  SolverInfo,
  SurfaceMode,
  TelemetryMessage,
} from "../api/types";
import type {
  Preset3DUpdatePayload,
  PresetUpdatePayload,
} from "../api/wsClient";
import { COLORMAP_LIST } from "../viewport2d/colormaps";
import { CpChart } from "./CpChart";

const GRID_PRESETS_2D: Array<{ label: string; width: number; height: number }> = [
  { label: "256×128", width: 256, height: 128 },
  { label: "384×192", width: 384, height: 192 },
  { label: "512×256", width: 512, height: 256 },
];

const GRID_PRESETS_3D: Array<{
  label: string;
  width: number;
  height: number;
  depth: number;
}> = [
  { label: "96×48×48", width: 96, height: 48, depth: 48 },
  { label: "128×64×64", width: 128, height: 64, depth: 64 },
  { label: "160×80×80", width: 160, height: 80, depth: 80 },
];

const GEOMETRY_PRESETS_3D: Array<{ id: Preset3DId; label: string }> = [
  { id: "sphere", label: "Сфера" },
  { id: "wing", label: "Крыло" },
  { id: "ahmed", label: "Ahmed" },
  { id: "rocket", label: "Ракета" },
  { id: "box", label: "Куб" },
  { id: "cylinder", label: "Цилиндр" },
  { id: "empty", label: "Пусто" },
];

const SLICE_AXES: Array<{ id: SliceAxis; label: string }> = [
  { id: "xy", label: "XY (сбоку)" },
  { id: "xz", label: "XZ (сверху)" },
  { id: "yz", label: "YZ (спереди)" },
];

const SURFACE_MODES: Array<{ id: SurfaceMode; label: string }> = [
  { id: "cp", label: "Давление Cp" },
  { id: "speed", label: "Скорость" },
  { id: "solid", label: "CAD" },
];

const GEOMETRY_PRESETS: Array<{ id: PresetId; label: string }> = [
  { id: "cylinder", label: "Цилиндр" },
  { id: "naca", label: "NACA" },
  { id: "square", label: "Квадрат" },
  { id: "wedge", label: "Клин" },
  { id: "empty", label: "Пусто" },
];

const FLUID_PRESETS: Array<{
  id: FluidPresetId;
  label: string;
  applyBenchmark?: boolean;
}> = [
  { id: "air", label: "Воздух 20°C" },
  { id: "water", label: "Вода 20°C" },
  { id: "benchmark_re100", label: "Эталон Re=100", applyBenchmark: true },
];

const NACA_QUICK_CODES = ["0012", "2412", "4412", "0018"];

interface ControlPanelProps {
  availableSolvers: SolverCatalogItem[];
  solver: SolverInfo | null;
  runtime: RuntimeInfo | null;
  mode: AppMode;
  engineering: EngineeringPayload | null;
  sessionState: SessionState;
  telemetry: TelemetryMessage | null;
  colormapId: ColormapId;
  smoothRendering: boolean;
  showObstacle: boolean;
  showSlice3D?: boolean;
  sliceOpacity3D?: number;
  showParticles3D?: boolean;
  showStreamlines3D?: boolean;
  surfaceMode?: SurfaceMode;
  customMeshName?: string | null;
  meshUploading?: boolean;
  meshUploadError?: string | null;
  onSelectSolver: (solverName: string) => void;
  onSelectField: (fieldName: string) => void;
  onSelectColormap: (id: ColormapId) => void;
  onSelectPreset: (payload: PresetUpdatePayload) => void;
  onSelectPreset3D: (payload: Preset3DUpdatePayload) => void;
  onUploadMesh3D?: (file: File) => void;
  onUpdateEngineering: (
    cfg: Partial<EngineeringConfig>,
    applyBenchmark?: boolean,
  ) => void;
  onResize: (width: number, height: number, depth?: number) => void;
  onParamChange: (patch: Record<string, number | boolean | string>) => void;
  onToggleSmooth: (val: boolean) => void;
  onToggleObstacle: (val: boolean) => void;
  onToggleSlice3D?: (val: boolean) => void;
  onChangeSliceOpacity3D?: (val: number) => void;
  onToggleParticles3D?: (val: boolean) => void;
  onToggleStreamlines3D?: (val: boolean) => void;
  onChangeSurfaceMode?: (mode: SurfaceMode) => void;
}

function SectionHeading({ title, note }: { title: string; note?: string }) {
  return (
    <div className="mb-1.5 flex items-baseline justify-between">
      <h2
        className="text-[11px] font-semibold uppercase tracking-wide"
        style={{ color: "var(--text-secondary)" }}
      >
        {title}
      </h2>
      {note && (
        <span
          className="font-mono-tabular text-[10px]"
          style={{ color: "var(--text-muted)" }}
        >
          {note}
        </span>
      )}
    </div>
  );
}

export function ControlPanel({
  availableSolvers,
  solver,
  runtime,
  mode,
  engineering,
  sessionState,
  telemetry,
  colormapId,
  smoothRendering,
  showObstacle,
  showSlice3D = true,
  sliceOpacity3D = 0.78,
  showParticles3D = true,
  showStreamlines3D = false,
  surfaceMode = "cp",
  customMeshName = null,
  meshUploading = false,
  meshUploadError = null,
  onSelectSolver,
  onSelectField,
  onSelectColormap,
  onSelectPreset,
  onSelectPreset3D,
  onUploadMesh3D,
  onUpdateEngineering,
  onResize,
  onParamChange,
  onToggleSmooth,
  onToggleObstacle,
  onToggleSlice3D,
  onChangeSliceOpacity3D,
  onToggleParticles3D,
  onToggleStreamlines3D,
  onChangeSurfaceMode,
}: ControlPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const { params } = sessionState;
  const solverName = solver?.name ?? "lbm_2d";
  const is3D = (solver?.dimension ?? 2) === 3;
  const isLbm =
    solverName === "lbm_2d" ||
    solverName === "lbm_les_2d" ||
    solverName === "lbm_3d";
  const isLes = solverName === "lbm_les_2d" || solverName === "lbm_3d";
  const isStable = solverName === "stable_2d" || solverName === "stable_3d";
  const isPanel = solverName === "panel_2d";
  const isEng = mode === "engineering";

  const activeWidth = solver?.width ?? (is3D ? 96 : 384);
  const activeHeight = solver?.height ?? (is3D ? 48 : 192);
  const activeDepth = solver?.depth ?? 48;

  const activePreset = (params.preset ?? (isPanel ? "naca" : "cylinder")) as PresetId;
  const activePreset3D = (params.preset_3d ?? "sphere") as Preset3DId;
  const nacaCode = String(params.naca_code ?? "2412");
  const aoaDeg = Number(params.aoa_deg ?? 0);
  const pitchDeg = Number(params.pitch_deg ?? 8);
  const yawDeg = Number(params.yaw_deg ?? 0);
  const rollDeg = Number(params.roll_deg ?? 0);
  const sizeRatio = Number(params.size_ratio ?? (is3D ? 0.32 : 0.22));
  const spanRatio = Number(params.span_ratio ?? 0.62);
  const sliceAxis = (params.slice_axis ?? "xy") as SliceAxis;
  const slicePos = Number(params.slice_pos ?? 0.5);
  const sliceIndex = Number(
    params.slice_index ??
      Math.round(
        slicePos *
          ((sliceAxis === "xz"
            ? activeHeight
            : sliceAxis === "yz"
              ? activeWidth
              : activeDepth) -
            1),
      ),
  );
  const sliceDimMax =
    sliceAxis === "xz"
      ? activeHeight
      : sliceAxis === "yz"
        ? activeWidth
        : activeDepth;
  const sliceCoordName =
    sliceAxis === "xz" ? "y" : sliceAxis === "yz" ? "x" : "z";

  const solvers2D = availableSolvers.filter((s) => s.dimension === 2);
  const solvers3D = availableSolvers.filter((s) => s.dimension === 3);
  const visibleSolvers = is3D ? solvers3D : solvers2D;

  const uInlet = Number(params.u_inlet ?? (isStable ? 1.4 : isPanel ? 1.0 : 0.085));
  const viscosity = Number(params.viscosity ?? (isLes ? 0.003 : 0.02));
  const smagCs = Number(params.smagorinsky_cs ?? 0.16);
  const vortEps = Number(params.vorticity_eps ?? 0.35);
  const pressIters = Number(params.pressure_iters ?? 36);
  const nPanels = Number(params.n_panels ?? 96);
  const streamCount = Number(params.streamline_count ?? 22);
  const smokeLines = Number(params.smoke_lines ?? 9);

  const [customNaca, setCustomNaca] = useState<string>("");

  // Smooth local state + 75ms debounce for 3D geometry sliders (prevents voxelization spam)
  const [slider3D, setSlider3D] = useState({
    pitch: pitchDeg,
    yaw: yawDeg,
    roll: rollDeg,
    size: sizeRatio,
    span: spanRatio,
  });
  const debounce3DRef = useRef<number | null>(null);

  useEffect(() => {
    setSlider3D({
      pitch: pitchDeg,
      yaw: yawDeg,
      roll: rollDeg,
      size: sizeRatio,
      span: spanRatio,
    });
  }, [pitchDeg, yawDeg, rollDeg, sizeRatio, spanRatio]);

  useEffect(() => {
    return () => {
      if (debounce3DRef.current !== null) {
        window.clearTimeout(debounce3DRef.current);
      }
    };
  }, []);

  // Local editable SI form fields synced from server engineering config
  const engCfg = engineering?.config;
  const engMap = engineering?.mapping;
  const [siU, setSiU] = useState<string>(String(engCfg?.u_si ?? 10));
  const [siRho, setSiRho] = useState<string>(String(engCfg?.rho_si ?? 1.225));
  const [siNu, setSiNu] = useState<string>(String(engCfg?.nu_si ?? 1.516e-5));
  const [siLen, setSiLen] = useState<string>(String(engCfg?.length_si ?? 0.1));

  useEffect(() => {
    if (!engCfg) return;
    setSiU(String(engCfg.u_si));
    setSiRho(String(engCfg.rho_si));
    setSiNu(engCfg.nu_si < 0.001 ? engCfg.nu_si.toExponential(3) : String(engCfg.nu_si));
    setSiLen(String(engCfg.length_si));
  }, [engCfg?.u_si, engCfg?.rho_si, engCfg?.nu_si, engCfg?.length_si]);

  const handleApplySi = (e: React.FormEvent) => {
    e.preventDefault();
    const uVal = parseFloat(siU);
    const rhoVal = parseFloat(siRho);
    const nuVal = parseFloat(siNu);
    const lenVal = parseFloat(siLen);
    if (
      !Number.isFinite(uVal) ||
      !Number.isFinite(rhoVal) ||
      !Number.isFinite(nuVal) ||
      !Number.isFinite(lenVal)
    ) {
      return;
    }
    onUpdateEngineering({
      u_si: uVal,
      rho_si: rhoVal,
      nu_si: nuVal,
      length_si: lenVal,
      fluid_preset: "custom",
    });
  };

  const applyPresetPatch = (patch: Partial<PresetUpdatePayload>) => {
    onSelectPreset({
      preset: patch.preset ?? activePreset,
      naca_code: patch.naca_code ?? nacaCode,
      aoa_deg: patch.aoa_deg ?? aoaDeg,
      size_ratio: patch.size_ratio ?? sizeRatio,
      reset_flow: patch.reset_flow ?? false,
    });
  };

  const applyPreset3DPatch = (
    patch: Partial<Preset3DUpdatePayload>,
    debounceMs = 0,
  ) => {
    if (debounce3DRef.current !== null) {
      window.clearTimeout(debounce3DRef.current);
      debounce3DRef.current = null;
    }
    const payload: Preset3DUpdatePayload = {
      preset_3d: patch.preset_3d ?? activePreset3D,
      naca_code: patch.naca_code ?? nacaCode,
      pitch_deg: patch.pitch_deg ?? slider3D.pitch,
      yaw_deg: patch.yaw_deg ?? slider3D.yaw,
      roll_deg: patch.roll_deg ?? slider3D.roll,
      size_ratio: patch.size_ratio ?? slider3D.size,
      span_ratio: patch.span_ratio ?? slider3D.span,
      reset_flow: patch.reset_flow ?? true,
    };
    if (debounceMs > 0) {
      debounce3DRef.current = window.setTimeout(() => {
        debounce3DRef.current = null;
        onSelectPreset3D(payload);
      }, debounceMs);
    } else {
      onSelectPreset3D(payload);
    }
  };

  const metrics = telemetry?.metrics;
  const reynolds = isEng ? (engMap?.re_effective ?? metrics?.reynolds) : metrics?.reynolds;
  const tau = metrics?.tau;
  const maxNuT = metrics?.max_nu_t;
  const maxSpeed = metrics?.max_speed;
  const maxDiv = metrics?.max_div;
  const solidCells = metrics?.solid_cells;

  const visiblePresets = isPanel
    ? GEOMETRY_PRESETS.filter((p) => p.id !== "empty")
    : GEOMETRY_PRESETS;

  const diagnosticRows: Array<[string, string]> = isPanel
    ? [
        ["Метод", "Hess–Smith (Kutta)"],
        ["Панелей", String(metrics?.n_panels ?? nPanels)],
        [
          "Cl (K–J / ∫Cp)",
          metrics?.cl !== undefined && metrics?.cl_pressure !== undefined
            ? `${metrics.cl.toFixed(3)} / ${metrics.cl_pressure.toFixed(3)}`
            : "—",
        ],
        [
          "Cp min / max",
          metrics?.cp_min !== undefined && metrics?.cp_max !== undefined
            ? `${metrics.cp_min.toFixed(2)} / ${metrics.cp_max.toFixed(2)}`
            : "—",
        ],
        ["Расчёт поля", telemetry ? `${telemetry.compute_ms.toFixed(2)} мс` : "—"],
      ]
    : isStable
      ? [
          ["Бэкенд", runtime ? `${runtime.arch.toUpperCase()} · Taichi` : "—"],
          ...(is3D
            ? [
                [
                  "3D-объём",
                  `${activeWidth}×${activeHeight}×${activeDepth}`,
                ] as [string, string],
                [
                  "A_ref / A_лоб",
                  metrics?.ref_area !== undefined
                    ? `${metrics.ref_area.toFixed(0)} / ${(metrics.frontal_area ?? metrics.ref_area).toFixed(0)}`
                    : "—",
                ] as [string, string],
                [
                  "Частицы GPU",
                  String(solver?.n_particles ?? 1536),
                ] as [string, string],
              ]
            : []),
          ["Макс. |u|", maxSpeed !== undefined ? `${maxSpeed.toFixed(3)} яч/шаг` : "—"],
          ["Макс. |∇·u|", maxDiv !== undefined ? maxDiv.toExponential(1) : "—"],
          [
            is3D ? "Вокселей тела" : "Ячеек тела",
            solidCells !== undefined ? solidCells.toLocaleString("ru-RU") : "—",
          ],
        ]
      : [
          ["Бэкенд", runtime ? `${runtime.arch.toUpperCase()} · Taichi` : "—"],
          ...(is3D
            ? [
                [
                  "3D-объём",
                  `${activeWidth}×${activeHeight}×${activeDepth}`,
                ] as [string, string],
                [
                  "A_ref / A_лоб",
                  metrics?.ref_area !== undefined
                    ? `${metrics.ref_area.toFixed(0)} / ${(metrics.frontal_area ?? metrics.ref_area).toFixed(0)}`
                    : "—",
                ] as [string, string],
                [
                  "Частицы GPU",
                  String(solver?.n_particles ?? 1536),
                ] as [string, string],
              ]
            : []),
          ["Релаксация τ", tau !== undefined ? tau.toFixed(4) : "—"],
          ...(isLes
            ? [
                [
                  "Макс. ν_t (LES)",
                  maxNuT !== undefined ? maxNuT.toFixed(5) : "—",
                ] as [string, string],
              ]
            : []),
          ["Макс. |u|", maxSpeed !== undefined ? `${maxSpeed.toFixed(4)} lu/ts` : "—"],
          [
            is3D ? "Вокселей тела" : "Ячеек тела",
            solidCells !== undefined ? solidCells.toLocaleString("ru-RU") : "—",
          ],
        ];

  return (
    <aside
      className="flex w-full shrink-0 flex-col overflow-y-auto border-t select-none lg:w-76 lg:border-t-0 lg:border-l"
      style={{
        backgroundColor: "var(--bg-panel)",
        borderColor: "var(--border)",
      }}
    >
      {/* 1. Dimension (2D / 3D) & Physics Method Selector */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="mb-1.5 flex items-center justify-between">
          <h2
            className="text-[11px] font-semibold uppercase tracking-wide"
            style={{ color: "var(--text-secondary)" }}
          >
            Физический метод
          </h2>
          <div
            className="flex overflow-hidden rounded-[3px] border text-[10.5px]"
            style={{ borderColor: "var(--border)" }}
          >
            <button
              type="button"
              onClick={() => {
                if (is3D) onSelectSolver(solvers2D[0]?.name ?? "lbm_2d");
              }}
              className="px-2 py-0.5 transition-colors"
              style={{
                backgroundColor: !is3D ? "var(--accent)" : "var(--bg-control)",
                color: !is3D ? "var(--accent-text)" : "var(--text-secondary)",
                fontWeight: !is3D ? 600 : 400,
              }}
            >
              2D
            </button>
            <button
              type="button"
              onClick={() => {
                if (!is3D) onSelectSolver(solvers3D[0]?.name ?? "lbm_3d");
              }}
              className="border-l px-2 py-0.5 transition-colors"
              style={{
                borderColor: "var(--border)",
                backgroundColor: is3D ? "var(--accent)" : "var(--bg-control)",
                color: is3D ? "var(--accent-text)" : "var(--text-secondary)",
                fontWeight: is3D ? 600 : 400,
              }}
            >
              3D GPU
            </button>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-1">
          {visibleSolvers.map((item) => {
            const active = item.name === solverName;
            return (
              <button
                key={item.name}
                type="button"
                onClick={() => onSelectSolver(item.name)}
                className="rounded-[3px] border px-2 py-1.5 text-left text-[11px] transition-colors"
                style={{
                  backgroundColor: active
                    ? "var(--accent)"
                    : "var(--bg-control)",
                  borderColor: active ? "var(--accent)" : "var(--border)",
                  color: active ? "var(--accent-text)" : "var(--text-primary)",
                  fontWeight: active ? 600 : 400,
                }}
              >
                {item.short_label}
              </button>
            );
          })}
        </div>
        {solver?.description && (
          <p
            className="mt-1.5 text-[10.5px] leading-snug"
            style={{ color: "var(--text-muted)" }}
          >
            {solver.description}
          </p>
        )}
      </section>

      {/* 1b. 3D Orthogonal Slice Selector (XY / XZ / YZ) */}
      {is3D && (
        <section
          className="border-b px-3.5 py-2.5"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <SectionHeading
            title="Срез 3D-объёма"
            note={`${sliceCoordName} = ${sliceIndex} / ${sliceDimMax}`}
          />
          <div className="grid grid-cols-3 gap-1">
            {SLICE_AXES.map((ax) => {
              const active = sliceAxis === ax.id;
              return (
                <button
                  key={ax.id}
                  type="button"
                  onClick={() => onParamChange({ slice_axis: ax.id })}
                  className="rounded-[3px] border px-1.5 py-1 text-[10.5px] transition-colors"
                  style={{
                    backgroundColor: active
                      ? "var(--bg-control-active)"
                      : "var(--bg-control)",
                    borderColor: active ? "var(--accent)" : "var(--border)",
                    color: "var(--text-primary)",
                    fontWeight: active ? 600 : 400,
                  }}
                >
                  {ax.label}
                </button>
              );
            })}
          </div>
          <label className="mt-2 flex flex-col gap-0.5 text-[12px]">
            <div className="flex items-baseline justify-between">
              <span style={{ color: "var(--text-secondary)" }}>
                Позиция среза
              </span>
              <span
                className="font-mono-tabular font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {(slicePos * 100).toFixed(0)}%
              </span>
            </div>
            <input
              type="range"
              className="sci-slider"
              min={0.04}
              max={0.96}
              step={0.02}
              value={slicePos}
              onChange={(e) =>
                onParamChange({ slice_pos: parseFloat(e.target.value) })
              }
            />
          </label>

          {/* 3D Scene Layers & Slice Opacity */}
          <div
            className="mt-2.5 grid grid-cols-2 gap-x-2 gap-y-1 border-t pt-2 text-[11px]"
            style={{
              borderColor: "var(--border-subtle)",
              color: "var(--text-primary)",
            }}
          >
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showSlice3D}
                onChange={(e) => onToggleSlice3D?.(e.target.checked)}
                style={{ accentColor: "var(--accent)" }}
              />
              <span>Срез поля</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showObstacle}
                onChange={(e) => onToggleObstacle(e.target.checked)}
                style={{ accentColor: "var(--accent)" }}
              />
              <span>3D-тело</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showParticles3D}
                onChange={(e) => onToggleParticles3D?.(e.target.checked)}
                style={{ accentColor: "var(--accent)" }}
              />
              <span>Частицы GPU</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showStreamlines3D}
                onChange={(e) => onToggleStreamlines3D?.(e.target.checked)}
                style={{ accentColor: "var(--accent)" }}
              />
              <span>Линии тока</span>
            </label>
          </div>

          {/* 3D Surface Coloring Mode (Surface Cp + Isobars / Near-Wall Speed / Matte CAD) */}
          {showObstacle && (
            <div
              className="mt-2 border-t pt-2"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="mb-1 flex items-baseline justify-between">
                <span
                  className="text-[11px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Окраска 3D-тела
                </span>
                <span
                  className="font-mono-tabular text-[10px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  {surfaceMode === "cp"
                    ? "RdBu + изобары"
                    : surfaceMode === "speed"
                      ? "Turbo |u|/U∞"
                      : "Матовый CAD"}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {SURFACE_MODES.map((sm) => {
                  const active = surfaceMode === sm.id;
                  return (
                    <button
                      key={sm.id}
                      type="button"
                      onClick={() => onChangeSurfaceMode?.(sm.id)}
                      className="rounded-[3px] border px-1.5 py-1 text-[10.5px] transition-colors"
                      style={{
                        backgroundColor: active
                          ? "var(--bg-control-active)"
                          : "var(--bg-control)",
                        borderColor: active ? "var(--accent)" : "var(--border)",
                        color: "var(--text-primary)",
                        fontWeight: active ? 600 : 400,
                      }}
                    >
                      {sm.label}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {showSlice3D && (
            <label className="mt-1.5 flex flex-col gap-0.5 text-[11.5px]">
              <div className="flex items-baseline justify-between">
                <span style={{ color: "var(--text-secondary)" }}>
                  Прозрачность среза
                </span>
                <span
                  className="font-mono-tabular font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  {(sliceOpacity3D * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                className="sci-slider"
                min={0.25}
                max={1.0}
                step={0.05}
                value={sliceOpacity3D}
                onChange={(e) =>
                  onChangeSliceOpacity3D?.(parseFloat(e.target.value))
                }
              />
            </label>
          )}
        </section>
      )}

      {/* 2. Engineering SI Inputs & Stability Guardrails (Engineering Mode Only) */}
      {isEng && (
        <section
          className="border-b px-3.5 py-2.5"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <SectionHeading
            title="Физические условия (СИ)"
            note={engMap ? `Re = ${engMap.re_target.toLocaleString("ru-RU")}` : undefined}
          />

          {/* Quick Fluid / Validation Presets */}
          <div className="mb-2 grid grid-cols-3 gap-1">
            {FLUID_PRESETS.map((fp) => {
              const active = engCfg?.fluid_preset === fp.id;
              return (
                <button
                  key={fp.id}
                  type="button"
                  onClick={() =>
                    onUpdateEngineering(
                      { fluid_preset: fp.id },
                      Boolean(fp.applyBenchmark),
                    )
                  }
                  className="rounded-[3px] border px-1.5 py-1 text-[10.5px] transition-colors"
                  style={{
                    backgroundColor: active
                      ? "var(--bg-control-active)"
                      : "var(--bg-control)",
                    borderColor: active ? "var(--accent)" : "var(--border)",
                    color: "var(--text-primary)",
                    fontWeight: active ? 600 : 400,
                  }}
                >
                  {fp.label}
                </button>
              );
            })}
          </div>

          <form onSubmit={handleApplySi} className="flex flex-col gap-1.5">
            <div className="grid grid-cols-2 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[11px]">
                <span style={{ color: "var(--text-muted)" }}>U∞ [м/с]</span>
                <input
                  type="text"
                  value={siU}
                  onChange={(e) => setSiU(e.target.value)}
                  className="font-mono-tabular rounded-[3px] border px-2 py-1 text-[11.5px]"
                  style={{
                    backgroundColor: "var(--bg-control)",
                    borderColor: "var(--border)",
                    color: "var(--text-primary)",
                  }}
                />
              </label>

              <label className="flex flex-col gap-0.5 text-[11px]">
                <span style={{ color: "var(--text-muted)" }}>L [м]</span>
                <input
                  type="text"
                  value={siLen}
                  onChange={(e) => setSiLen(e.target.value)}
                  className="font-mono-tabular rounded-[3px] border px-2 py-1 text-[11.5px]"
                  style={{
                    backgroundColor: "var(--bg-control)",
                    borderColor: "var(--border)",
                    color: "var(--text-primary)",
                  }}
                />
              </label>

              <label className="flex flex-col gap-0.5 text-[11px]">
                <span style={{ color: "var(--text-muted)" }}>ρ [кг/м³]</span>
                <input
                  type="text"
                  value={siRho}
                  onChange={(e) => setSiRho(e.target.value)}
                  className="font-mono-tabular rounded-[3px] border px-2 py-1 text-[11.5px]"
                  style={{
                    backgroundColor: "var(--bg-control)",
                    borderColor: "var(--border)",
                    color: "var(--text-primary)",
                  }}
                />
              </label>

              <label className="flex flex-col gap-0.5 text-[11px]">
                <span style={{ color: "var(--text-muted)" }}>ν [м²/с]</span>
                <input
                  type="text"
                  value={siNu}
                  onChange={(e) => setSiNu(e.target.value)}
                  className="font-mono-tabular rounded-[3px] border px-2 py-1 text-[11.5px]"
                  style={{
                    backgroundColor: "var(--bg-control)",
                    borderColor: "var(--border)",
                    color: "var(--text-primary)",
                  }}
                />
              </label>
            </div>

            <button
              type="submit"
              className="mt-0.5 h-7 w-full rounded-[3px] border text-[11.5px] font-medium transition-colors"
              style={{
                backgroundColor: "var(--accent)",
                borderColor: "var(--accent)",
                color: "var(--accent-text)",
              }}
            >
              Применить параметры СИ
            </button>
          </form>

          {/* Stability & Similarity Diagnostic Box */}
          {engMap && (
            <div
              className="mt-2 rounded-[3px] border px-2 py-1.5 text-[10.5px]"
              style={{
                backgroundColor: "var(--bg-surface)",
                borderColor:
                  engMap.stability_status === "warning"
                    ? "var(--status-warn)"
                    : "var(--status-ok)",
              }}
            >
              <div className="font-mono-tabular mb-1 flex flex-wrap gap-x-2.5 gap-y-0.5 text-[10px]">
                <span>
                  Δx=<strong>{(engMap.dx_m * 1000).toFixed(2)} мм</strong>
                </span>
                <span>
                  Δt=<strong>{(engMap.dt_s * 1000).toFixed(3)} мс</strong>
                </span>
                <span>
                  q=<strong>{engMap.q_dyn_si.toFixed(1)} Па</strong>
                </span>
              </div>
              <p
                className="leading-snug"
                style={{
                  color:
                    engMap.stability_status === "warning"
                      ? "var(--status-warn)"
                      : "var(--text-secondary)",
                }}
              >
                {engMap.stability_message}
              </p>
            </div>
          )}
        </section>
      )}

      {/* 3. Panel Method Cp(x/c) Live Plot */}
      {isPanel && metrics?.cp_upper && metrics?.cp_lower && (
        <section
          className="border-b px-3.5 py-2.5"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <SectionHeading title="График Cp(x/c) и Cl" note={`NACA ${nacaCode}`} />
          <CpChart
            cpUpper={metrics.cp_upper}
            cpLower={metrics.cp_lower}
            cl={metrics.cl ?? 0}
            cmC4={metrics.cm_c4 ?? 0}
            cpMin={metrics.cp_min ?? -1.5}
          />
        </section>
      )}

      {/* 4. Scalar Field */}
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

      {/* 5. Geometry & Airfoil Presets (2D or 3D) */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title={is3D ? "3D-геометрия препятствия" : "Геометрия препятствия"} />

        {is3D ? (
          <>
            <div className="grid grid-cols-3 gap-1">
              {GEOMETRY_PRESETS_3D.map((p) => {
                const active = activePreset3D === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      const defSize =
                        p.id === "wing"
                          ? 0.30
                          : p.id === "ahmed" || p.id === "rocket"
                            ? 0.34
                            : 0.32;
                      const defPitch = p.id === "wing" ? 8.0 : 0.0;
                      applyPreset3DPatch({
                        preset_3d: p.id,
                        size_ratio: defSize,
                        pitch_deg: defPitch,
                        yaw_deg: 0.0,
                        roll_deg: 0.0,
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

            {/* Custom STL / OBJ Mesh Upload */}
            <div className="mt-2">
              <input
                ref={fileInputRef}
                type="file"
                accept=".stl,.obj,.ply,.off"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file && onUploadMesh3D) {
                    onUploadMesh3D(file);
                  }
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                disabled={meshUploading}
                onClick={() => fileInputRef.current?.click()}
                className="flex h-7 w-full items-center justify-center gap-1.5 rounded-[3px] border px-2 text-[11px] font-medium transition-colors disabled:opacity-50"
                style={{
                  backgroundColor:
                    activePreset3D === "custom_mesh"
                      ? "var(--bg-control-active)"
                      : "var(--bg-control)",
                  borderColor:
                    activePreset3D === "custom_mesh"
                      ? "var(--accent)"
                      : "var(--border)",
                  color: "var(--text-primary)",
                }}
              >
                <Upload className="h-3.5 w-3.5" />
                <span className="truncate">
                  {meshUploading
                    ? "Вокселизация модели..."
                    : activePreset3D === "custom_mesh" && customMeshName
                      ? `Модель: ${customMeshName}`
                      : "Импорт .STL / .OBJ"}
                </span>
              </button>
              {meshUploadError && (
                <p
                  className="mt-1 text-[10.5px] leading-snug"
                  style={{ color: "var(--status-err)" }}
                >
                  {meshUploadError}
                </p>
              )}
            </div>

            {activePreset3D === "wing" && (
              <>
                <div className="mt-2 flex items-center gap-1">
                  {NACA_QUICK_CODES.map((code) => {
                    const active = nacaCode === code;
                    return (
                      <button
                        key={code}
                        type="button"
                        onClick={() => applyPreset3DPatch({ naca_code: code })}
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
                </div>
                <label className="mt-2 flex flex-col gap-0.5 text-[12px]">
                  <div className="flex items-baseline justify-between">
                    <span style={{ color: "var(--text-secondary)" }}>Размах крыла</span>
                    <span
                      className="font-mono-tabular font-medium"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {(slider3D.span * 100).toFixed(0)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    className="sci-slider"
                    min={0.30}
                    max={0.82}
                    step={0.02}
                    value={slider3D.span}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      setSlider3D((prev) => ({ ...prev, span: val }));
                      applyPreset3DPatch({ span_ratio: val }, 75);
                    }}
                  />
                </label>
              </>
            )}

            {activePreset3D !== "empty" && activePreset3D !== "sphere" && (
              <>
                <label className="mt-2 flex flex-col gap-0.5 text-[12px]">
                  <div className="flex items-baseline justify-between">
                    <span style={{ color: "var(--text-secondary)" }}>
                      Тангаж (Pitch α)
                    </span>
                    <span
                      className="font-mono-tabular font-medium"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {slider3D.pitch > 0
                        ? `+${slider3D.pitch.toFixed(1)}°`
                        : `${slider3D.pitch.toFixed(1)}°`}
                    </span>
                  </div>
                  <input
                    type="range"
                    className="sci-slider"
                    min={-20}
                    max={25}
                    step={1}
                    value={slider3D.pitch}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      setSlider3D((prev) => ({ ...prev, pitch: val }));
                      applyPreset3DPatch({ pitch_deg: val }, 75);
                    }}
                  />
                </label>
                <label className="mt-1.5 flex flex-col gap-0.5 text-[12px]">
                  <div className="flex items-baseline justify-between">
                    <span style={{ color: "var(--text-secondary)" }}>
                      Рыскание (Yaw β)
                    </span>
                    <span
                      className="font-mono-tabular font-medium"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {slider3D.yaw > 0
                        ? `+${slider3D.yaw.toFixed(1)}°`
                        : `${slider3D.yaw.toFixed(1)}°`}
                    </span>
                  </div>
                  <input
                    type="range"
                    className="sci-slider"
                    min={-25}
                    max={25}
                    step={1}
                    value={slider3D.yaw}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      setSlider3D((prev) => ({ ...prev, yaw: val }));
                      applyPreset3DPatch({ yaw_deg: val }, 75);
                    }}
                  />
                </label>
                <label className="mt-1.5 flex flex-col gap-0.5 text-[12px]">
                  <div className="flex items-baseline justify-between">
                    <span style={{ color: "var(--text-secondary)" }}>
                      Крен (Roll γ)
                    </span>
                    <span
                      className="font-mono-tabular font-medium"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {slider3D.roll > 0
                        ? `+${slider3D.roll.toFixed(1)}°`
                        : `${slider3D.roll.toFixed(1)}°`}
                    </span>
                  </div>
                  <input
                    type="range"
                    className="sci-slider"
                    min={-45}
                    max={45}
                    step={1}
                    value={slider3D.roll}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      setSlider3D((prev) => ({ ...prev, roll: val }));
                      applyPreset3DPatch({ roll_deg: val }, 75);
                    }}
                  />
                </label>
              </>
            )}

            {activePreset3D !== "empty" && (
              <label className="mt-1.5 flex flex-col gap-0.5 text-[12px]">
                <div className="flex items-baseline justify-between">
                  <span style={{ color: "var(--text-secondary)" }}>
                    {activePreset3D === "wing" ? "Хорда крыла" : "Размер тела"}
                  </span>
                  <span
                    className="font-mono-tabular font-medium"
                    style={{ color: "var(--text-primary)" }}
                  >
                    {(slider3D.size * 100).toFixed(0)}%
                  </span>
                </div>
                <input
                  type="range"
                  className="sci-slider"
                  min={0.18}
                  max={0.48}
                  step={0.02}
                  value={slider3D.size}
                  onChange={(e) => {
                    const val = parseFloat(e.target.value);
                    setSlider3D((prev) => ({ ...prev, size: val }));
                    applyPreset3DPatch({ size_ratio: val }, 75);
                  }}
                />
              </label>
            )}
          </>
        ) : (
          <>
            <div className={`grid gap-1 ${isPanel ? "grid-cols-2" : "grid-cols-3"}`}>
              {visiblePresets.map((p) => {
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

            {activePreset === "naca" && (
              <div className="mt-2 flex items-center gap-1">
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
            )}

            {(activePreset === "naca" ||
              activePreset === "square" ||
              activePreset === "wedge") && (
              <label className="mt-2 flex flex-col gap-0.5 text-[12px]">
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

            {activePreset !== "empty" && (
              <label className="mt-1.5 flex flex-col gap-0.5 text-[12px]">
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
                  min={activePreset === "naca" ? 0.16 : 0.08}
                  max={activePreset === "naca" ? 0.42 : 0.36}
                  step={0.01}
                  value={sizeRatio}
                  onChange={(e) =>
                    applyPresetPatch({ size_ratio: parseFloat(e.target.value) })
                  }
                />
              </label>
            )}
          </>
        )}
      </section>

      {/* 6. Method-Specific Solver Parameters (hidden u_inlet/viscosity in SI Engineering mode) */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading
          title="Параметры солвера"
          note={
            !isPanel && reynolds !== undefined
              ? `Re ≈ ${reynolds.toFixed(0)}`
              : undefined
          }
        />

        <div className="flex flex-col gap-2">
          {isLbm && (
            <>
              {!isEng && (
                <>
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
                      min={isLes ? 0.0005 : 0.005}
                      max={isLes ? 0.03 : 0.06}
                      step={isLes ? 0.0005 : 0.001}
                      value={viscosity}
                      onChange={(e) =>
                        onParamChange({ viscosity: parseFloat(e.target.value) })
                      }
                    />
                  </label>
                </>
              )}

              {isLes && (
                <label className="flex flex-col gap-0.5 text-[12px]">
                  <div className="flex items-baseline justify-between">
                    <span style={{ color: "var(--text-secondary)" }}>
                      Smagorinsky Cs
                    </span>
                    <span
                      className="font-mono-tabular font-medium"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {smagCs.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    className="sci-slider"
                    min={0.05}
                    max={0.32}
                    step={0.01}
                    value={smagCs}
                    onChange={(e) =>
                      onParamChange({ smagorinsky_cs: parseFloat(e.target.value) })
                    }
                  />
                </label>
              )}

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
                  max={is3D ? 10 : 24}
                  step={1}
                  value={sessionState.substeps}
                  onChange={(e) =>
                    onParamChange({ substeps: parseInt(e.target.value, 10) })
                  }
                />
              </label>
            </>
          )}

          {isStable && (
            <>
              {!isEng && (
                <>
                  <label className="flex flex-col gap-0.5 text-[12px]">
                    <div className="flex items-baseline justify-between">
                      <span style={{ color: "var(--text-secondary)" }}>Скорость входа u₀</span>
                      <span
                        className="font-mono-tabular font-medium"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {uInlet.toFixed(2)} яч/шаг
                      </span>
                    </div>
                    <input
                      type="range"
                      className="sci-slider"
                      min={0.3}
                      max={3.5}
                      step={0.1}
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
                        {viscosity.toFixed(3)}
                      </span>
                    </div>
                    <input
                      type="range"
                      className="sci-slider"
                      min={0.0}
                      max={0.25}
                      step={0.005}
                      value={viscosity}
                      onChange={(e) =>
                        onParamChange({ viscosity: parseFloat(e.target.value) })
                      }
                    />
                  </label>
                </>
              )}

              <label className="flex flex-col gap-0.5 text-[12px]">
                <div className="flex items-baseline justify-between">
                  <span style={{ color: "var(--text-secondary)" }}>
                    Удержание вихрей ε
                  </span>
                  <span
                    className="font-mono-tabular font-medium"
                    style={{ color: "var(--text-primary)" }}
                  >
                    {vortEps.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  className="sci-slider"
                  min={0.0}
                  max={1.2}
                  step={0.05}
                  value={vortEps}
                  onChange={(e) =>
                    onParamChange({ vorticity_eps: parseFloat(e.target.value) })
                  }
                />
              </label>

              <label className="flex flex-col gap-0.5 text-[12px]">
                <div className="flex items-baseline justify-between">
                  <span style={{ color: "var(--text-secondary)" }}>
                    Итераций давления
                  </span>
                  <span
                    className="font-mono-tabular font-medium"
                    style={{ color: "var(--text-primary)" }}
                  >
                    {pressIters}
                  </span>
                </div>
                <input
                  type="range"
                  className="sci-slider"
                  min={16}
                  max={64}
                  step={4}
                  value={pressIters}
                  onChange={(e) =>
                    onParamChange({ pressure_iters: parseInt(e.target.value, 10) })
                  }
                />
              </label>
            </>
          )}

          {isPanel && (
            <>
              <label className="flex flex-col gap-0.5 text-[12px]">
                <div className="flex items-baseline justify-between">
                  <span style={{ color: "var(--text-secondary)" }}>Число панелей N</span>
                  <span
                    className="font-mono-tabular font-medium"
                    style={{ color: "var(--text-primary)" }}
                  >
                    {nPanels}
                  </span>
                </div>
                <input
                  type="range"
                  className="sci-slider"
                  min={48}
                  max={144}
                  step={8}
                  value={nPanels}
                  onChange={(e) =>
                    onParamChange({ n_panels: parseInt(e.target.value, 10) })
                  }
                />
              </label>

              <label className="flex flex-col gap-0.5 text-[12px]">
                <div className="flex items-baseline justify-between">
                  <span style={{ color: "var(--text-secondary)" }}>Линий тока ψ</span>
                  <span
                    className="font-mono-tabular font-medium"
                    style={{ color: "var(--text-primary)" }}
                  >
                    {streamCount}
                  </span>
                </div>
                <input
                  type="range"
                  className="sci-slider"
                  min={10}
                  max={36}
                  step={2}
                  value={streamCount}
                  onChange={(e) =>
                    onParamChange({ streamline_count: parseInt(e.target.value, 10) })
                  }
                />
              </label>
            </>
          )}

          {!isPanel && sessionState.active_field === "smoke" && (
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

      {/* 7. Client Colormap */}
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

      {/* 8. Mesh & Display */}
      <section
        className="border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <SectionHeading title={is3D ? "3D-сетка и отображение" : "Сетка и отображение"} />
        <div
          className="grid grid-cols-3 overflow-hidden rounded-[3px] border"
          style={{ borderColor: "var(--border)" }}
        >
          {is3D
            ? GRID_PRESETS_3D.map((preset, idx) => {
                const active =
                  preset.width === activeWidth &&
                  preset.height === activeHeight &&
                  preset.depth === activeDepth;
                return (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() =>
                      onResize(preset.width, preset.height, preset.depth)
                    }
                    className="font-mono-tabular py-1 text-[10.5px] transition-colors"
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
              })
            : GRID_PRESETS_2D.map((preset, idx) => {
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

      {/* 9. Diagnostics Table */}
      <section className="px-3.5 py-2.5">
        <SectionHeading title="Диагностика" />
        <table className="font-mono-tabular w-full border-collapse text-[11px]">
          <tbody>
            {diagnosticRows.map(([label, value]) => (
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
