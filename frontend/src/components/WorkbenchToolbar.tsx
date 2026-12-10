import { Moon, Pause, Play, RotateCcw, StepForward, Sun } from "lucide-react";
import type { ConnectionStatus, RuntimeInfo, SessionState } from "../api/types";

export type ThemeMode = "light" | "dark";

interface WorkbenchToolbarProps {
  status: ConnectionStatus;
  runtime: RuntimeInfo | null;
  sessionState: SessionState;
  theme: ThemeMode;
  onTogglePause: () => void;
  onStepOnce: () => void;
  onReset: () => void;
  onToggleTheme: () => void;
}

export function WorkbenchToolbar({
  status,
  runtime,
  sessionState,
  theme,
  onTogglePause,
  onStepOnce,
  onReset,
  onToggleTheme,
}: WorkbenchToolbarProps) {
  const isConnected = status === "connected";

  return (
    <header
      className="flex h-10 shrink-0 items-center justify-between gap-3 border-b px-3 select-none"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderColor: "var(--border)",
      }}
    >
      {/* Left: App title + flat transport controls */}
      <div className="flex items-center gap-3">
        <div className="flex items-baseline gap-2">
          <span
            className="text-[13px] font-semibold tracking-tight"
            style={{ color: "var(--text-primary)" }}
          >
            AeroLab
          </span>
          <span
            className="hidden text-[11px] sm:inline"
            style={{ color: "var(--text-muted)" }}
          >
            Этап 1 · GPU Benchmark
          </span>
        </div>

        <div
          className="h-4 w-px"
          style={{ backgroundColor: "var(--border)" }}
        />

        {/* Flat CAD/ParaView-style transport group */}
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
            title="Выполнить 1 шаг расчёта"
            className="flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[12px] transition-colors hover:opacity-90"
            style={{
              backgroundColor: "var(--bg-control)",
              borderColor: "var(--border)",
              color: "var(--text-primary)",
            }}
          >
            <StepForward className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Шаг</span>
          </button>

          <button
            type="button"
            onClick={onReset}
            title="Сбросить поле и время"
            className="flex h-7 items-center gap-1 rounded-[3px] border px-2 text-[12px] transition-colors hover:opacity-90"
            style={{
              backgroundColor: "var(--bg-control)",
              borderColor: "var(--border)",
              color: "var(--text-primary)",
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Сброс</span>
          </button>
        </div>
      </div>

      {/* Right: Plain compute indicator + Light/Dark switch */}
      <div className="flex items-center gap-3 text-[12px]">
        <div
          className="hidden items-center gap-2 md:flex"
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

        <div
          className="hidden h-4 w-px md:block"
          style={{ backgroundColor: "var(--border)" }}
        />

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
