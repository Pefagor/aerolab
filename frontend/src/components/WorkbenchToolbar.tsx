import {
  Camera,
  Crosshair,
  Download,
  Eraser,
  Moon,
  Paintbrush,
  Pause,
  Play,
  RotateCcw,
  StepForward,
  Sun,
  Trash2,
} from "lucide-react";
import type {
  AppMode,
  ConnectionStatus,
  RuntimeInfo,
  SessionState,
  SolverInfo,
  ToolMode,
} from "../api/types";

export type ThemeMode = "light" | "dark";

const BRUSH_SIZES = [3, 6, 10, 16];

interface WorkbenchToolbarProps {
  status: ConnectionStatus;
  runtime: RuntimeInfo | null;
  solver: SolverInfo | null;
  sessionState: SessionState;
  mode: AppMode;
  theme: ThemeMode;
  toolMode: ToolMode;
  brushRadius: number;
  onSelectMode: (mode: AppMode) => void;
  onTogglePause: () => void;
  onStepOnce: () => void;
  onReset: () => void;
  onSelectTool: (tool: ToolMode) => void;
  onSelectBrushRadius: (radius: number) => void;
  onClearObstacles: () => void;
  onExportPng: () => void;
  onToggleTheme: () => void;
}

export function WorkbenchToolbar({
  status,
  runtime,
  solver,
  sessionState,
  mode,
  theme,
  toolMode,
  brushRadius,
  onSelectMode,
  onTogglePause,
  onStepOnce,
  onReset,
  onSelectTool,
  onSelectBrushRadius,
  onClearObstacles,
  onExportPng,
  onToggleTheme,
}: WorkbenchToolbarProps) {
  const isConnected = status === "connected";
  const supportsBrush = solver?.supports_brush ?? true;
  const isSteady = solver?.is_steady ?? false;
  const is3D = (solver?.dimension ?? 2) === 3;

  const toolItems: Array<{
    id: ToolMode;
    label: string;
    icon: typeof Crosshair;
    disabled?: boolean;
  }> = [
    { id: "probe", label: "Зонд", icon: Crosshair },
    { id: "brush", label: "Кисть", icon: Paintbrush, disabled: !supportsBrush },
    { id: "eraser", label: "Ластик", icon: Eraser, disabled: !supportsBrush },
  ];

  return (
    <header
      className="flex min-h-10 shrink-0 flex-wrap items-center justify-between gap-2 border-b px-3 py-1 select-none"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderColor: "var(--border)",
      }}
    >
      {/* Left: Title + Global Mode Switch + Transport */}
      <div className="flex flex-wrap items-center gap-2.5">
        <span
          className="text-[13px] font-semibold tracking-tight"
          style={{ color: "var(--text-primary)" }}
        >
          AeroLab
        </span>

        {/* Global Mode Switch: Sandbox <-> Engineering SI */}
        <div
          className="flex overflow-hidden rounded-[3px] border"
          style={{ borderColor: "var(--border)" }}
        >
          {(
            [
              ["sandbox", "Песочница"],
              ["engineering", "Инженерный"],
            ] as Array<[AppMode, string]>
          ).map(([mId, mLabel], idx) => {
            const active = mode === mId;
            return (
              <button
                key={mId}
                type="button"
                onClick={() => onSelectMode(mId)}
                className="h-7 px-2.5 text-[11.5px] transition-colors"
                style={{
                  backgroundColor: active
                    ? "var(--accent)"
                    : "var(--bg-control)",
                  color: active ? "var(--accent-text)" : "var(--text-primary)",
                  borderLeft: idx > 0 ? "1px solid var(--border)" : "none",
                  fontWeight: active ? 600 : 400,
                }}
              >
                {mLabel}
              </button>
            );
          })}
        </div>

        <div className="h-4 w-px" style={{ backgroundColor: "var(--border)" }} />

        {isSteady ? (
          <div className="flex items-center gap-1.5">
            <span
              className="font-mono-tabular rounded-[3px] border px-2 py-1 text-[11px]"
              style={{
                backgroundColor: "var(--bg-control)",
                borderColor: "var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              Стационарный
            </span>
            <button
              type="button"
              onClick={onReset}
              title="Пересчитать потенциальное обтекание"
              className="flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[12px] transition-colors"
              style={{
                backgroundColor: "var(--bg-control)",
                borderColor: "var(--border)",
                color: "var(--text-primary)",
              }}
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={onTogglePause}
              className="flex h-7 items-center gap-1.5 rounded-[3px] border px-2.5 text-[12px] font-medium transition-colors"
              style={
                sessionState.paused
                  ? {
                      backgroundColor: "var(--accent)",
                      borderColor: "var(--accent)",
                      color: "var(--accent-text)",
                    }
                  : {
                      backgroundColor: "var(--bg-control)",
                      borderColor: "var(--border)",
                      color: "var(--text-primary)",
                    }
              }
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
              title="Выполнить 1 пакет шагов"
              className="flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[12px] transition-colors"
              style={{
                backgroundColor: "var(--bg-control)",
                borderColor: "var(--border)",
                color: "var(--text-primary)",
              }}
            >
              <StepForward className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              onClick={onReset}
              title="Сбросить расчёт и историю"
              className="flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[12px] transition-colors"
              style={{
                backgroundColor: "var(--bg-control)",
                borderColor: "var(--border)",
                color: "var(--text-primary)",
              }}
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Center: Interactive Tools + Engineering Exports */}
      <div className="flex flex-wrap items-center gap-2">
        <div
          className="flex overflow-hidden rounded-[3px] border"
          style={{ borderColor: "var(--border)" }}
        >
          {toolItems.map((item, idx) => {
            const Icon = item.icon;
            const active = toolMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                disabled={item.disabled}
                title={
                  item.disabled
                    ? "Доступно для сеточных солверов (LBM, Stable Fluids)"
                    : item.label
                }
                onClick={() => onSelectTool(item.id)}
                className="flex h-7 items-center gap-1.5 px-2.5 text-[12px] transition-colors disabled:cursor-not-allowed disabled:opacity-40"
                style={{
                  backgroundColor: active
                    ? "var(--accent)"
                    : "var(--bg-control)",
                  color: active ? "var(--accent-text)" : "var(--text-primary)",
                  borderLeft: idx > 0 ? "1px solid var(--border)" : "none",
                  fontWeight: active ? 600 : 400,
                }}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>

        {supportsBrush && (toolMode === "brush" || toolMode === "eraser") && (
          <div className="flex items-center gap-1">
            <span
              className="font-mono-tabular text-[11px]"
              style={{ color: "var(--text-muted)" }}
            >
              R:
            </span>
            <div
              className="flex overflow-hidden rounded-[3px] border"
              style={{ borderColor: "var(--border)" }}
            >
              {BRUSH_SIZES.map((sz, idx) => {
                const active = brushRadius === sz;
                return (
                  <button
                    key={sz}
                    type="button"
                    onClick={() => onSelectBrushRadius(sz)}
                    className="font-mono-tabular h-7 px-2 text-[11px] transition-colors"
                    style={{
                      backgroundColor: active
                        ? "var(--bg-control-active)"
                        : "var(--bg-control)",
                      color: active ? "var(--accent)" : "var(--text-secondary)",
                      borderLeft: idx > 0 ? "1px solid var(--border)" : "none",
                      fontWeight: active ? 600 : 400,
                    }}
                  >
                    {sz}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {supportsBrush && (
          <button
            type="button"
            onClick={onClearObstacles}
            title="Удалить все препятствия"
            className="flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[11.5px] transition-colors"
            style={{
              backgroundColor: "var(--bg-control)",
              borderColor: "var(--border)",
              color: "var(--text-secondary)",
            }}
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">Очистить</span>
          </button>
        )}

        {/* Export buttons (CSV / JSON / VTI / PNG) */}
        <div className="h-4 w-px" style={{ backgroundColor: "var(--border)" }} />
        <div className="flex items-center gap-1">
          {mode === "engineering" && (
            <>
              <a
                href="/api/export/csv"
                download="aerolab_report.csv"
                title="Скачать временной ряд сил и невязки в CSV"
                className="font-mono-tabular flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[11px] transition-colors"
                style={{
                  backgroundColor: "var(--bg-control)",
                  borderColor: "var(--border)",
                  color: "var(--text-primary)",
                }}
              >
                <Download className="h-3 w-3" />
                CSV
              </a>
              <a
                href="/api/export/json"
                download="aerolab_report.json"
                title="Скачать полный инженерный отчёт в JSON"
                className="font-mono-tabular flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[11px] transition-colors"
                style={{
                  backgroundColor: "var(--bg-control)",
                  borderColor: "var(--border)",
                  color: "var(--text-primary)",
                }}
              >
                <Download className="h-3 w-3" />
                JSON
              </a>
            </>
          )}
          {is3D && (
            <a
              href="/api/export/vti"
              download="aerolab_3d.vti"
              title="Экспортировать 3D-объём в формат VTK (.vti) для ParaView"
              className="font-mono-tabular flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[11px] transition-colors"
              style={{
                backgroundColor: "var(--bg-control)",
                borderColor: "var(--border)",
                color: "var(--text-primary)",
              }}
            >
              <Download className="h-3 w-3" />
              VTI
            </a>
          )}
          <button
            type="button"
            onClick={onExportPng}
            title="Сохранить снимок текущего вида в PNG"
            className="font-mono-tabular flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[11px] transition-colors"
            style={{
              backgroundColor: "var(--bg-control)",
              borderColor: "var(--border)",
              color: "var(--text-primary)",
            }}
          >
            <Camera className="h-3 w-3" />
            PNG
          </button>
        </div>
      </div>

      {/* Right: Hardware indicator + Theme switch */}
      <div className="flex items-center gap-2.5 text-[12px]">
        <div
          className="hidden items-center gap-1.5 xl:flex"
          style={{ color: "var(--text-secondary)" }}
        >
          <span
            className="inline-block h-2 w-2 rounded-full"
            style={{
              backgroundColor: isConnected
                ? "var(--status-ok)"
                : "var(--status-err)",
            }}
          />
          <span className="font-mono-tabular text-[11px]">
            {runtime ? runtime.device_label : "Инициализация..."}
          </span>
        </div>

        <button
          type="button"
          onClick={onToggleTheme}
          title={
            theme === "light"
              ? "Переключить на матовую тёмную тему"
              : "Переключить на светлую инженерную тему"
          }
          className="flex h-7 items-center gap-1.5 rounded-[3px] border px-2 text-[11px] transition-colors"
          style={{
            backgroundColor: "var(--bg-control)",
            borderColor: "var(--border)",
            color: "var(--text-secondary)",
          }}
        >
          {theme === "light" ? (
            <>
              <Moon className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Тёмная</span>
            </>
          ) : (
            <>
              <Sun className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Светлая</span>
            </>
          )}
        </button>
      </div>
    </header>
  );
}
