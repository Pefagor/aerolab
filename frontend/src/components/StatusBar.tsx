import type { ConnectionStatus, RuntimeInfo, TelemetryMessage } from "../api/types";

interface StatusBarProps {
  status: ConnectionStatus;
  runtime: RuntimeInfo | null;
  renderFps: number;
  rttMs: number | null;
  bandwidthMBps: number;
  telemetry: TelemetryMessage | null;
  gridWidth: number;
  gridHeight: number;
}

export function StatusBar({
  status,
  runtime,
  renderFps,
  rttMs,
  bandwidthMBps,
  telemetry,
  gridWidth,
  gridHeight,
}: StatusBarProps) {
  const isConnected = status === "connected";
  const statusText =
    status === "connected"
      ? "Подключено"
      : status === "reconnecting"
        ? "Переподключение..."
        : "Подключение...";

  const reynolds = telemetry?.metrics?.reynolds;
  const mach = telemetry?.metrics?.mach_lattice;

  return (
    <footer
      className="font-mono-tabular flex min-h-7 shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-1 border-t px-3 py-1 text-[11px] select-none"
      style={{
        backgroundColor: "var(--bg-statusbar)",
        borderColor: "var(--border)",
        color: "var(--text-secondary)",
      }}
    >
      {/* Left: Connection + Backend + Grid */}
      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
        <span className="flex items-center gap-1.5">
          <span
            className="inline-block h-1.5 w-1.5 rounded-full"
            style={{
              backgroundColor: isConnected
                ? "var(--status-ok)"
                : "var(--status-err)",
            }}
          />
          <span style={{ color: "var(--text-primary)" }}>{statusText}</span>
        </span>

        <span style={{ color: "var(--border-strong)" }}>|</span>

        <span>
          {runtime
            ? `${runtime.device_label} · Taichi ${runtime.taichi_version}`
            : "Ожидание сервера"}
        </span>

        <span className="hidden sm:inline" style={{ color: "var(--border-strong)" }}>
          |
        </span>

        <span className="hidden sm:inline">
          {gridWidth}×{gridHeight} ({(gridWidth * gridHeight).toLocaleString("ru-RU")})
        </span>

        {reynolds !== undefined && (
          <>
            <span style={{ color: "var(--border-strong)" }}>|</span>
            <span>
              Re:{" "}
              <strong style={{ color: "var(--text-primary)" }}>
                {reynolds.toFixed(0)}
              </strong>
            </span>
          </>
        )}

        {mach !== undefined && (
          <>
            <span className="hidden md:inline" style={{ color: "var(--border-strong)" }}>
              |
            </span>
            <span className="hidden md:inline">
              Ma:{" "}
              <strong style={{ color: "var(--text-primary)" }}>
                {mach.toFixed(3)}
              </strong>
            </span>
          </>
        )}
      </div>

      {/* Right: Real-time numeric telemetry */}
      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
        <span>
          FPS:{" "}
          <strong style={{ color: "var(--text-primary)" }}>
            {renderFps.toFixed(0)}
          </strong>
          {telemetry ? ` / ${telemetry.server_fps.toFixed(0)} srv` : ""}
        </span>

        <span style={{ color: "var(--border-strong)" }}>|</span>

        <span>
          GPU:{" "}
          <strong style={{ color: "var(--text-primary)" }}>
            {telemetry ? `${telemetry.compute_ms.toFixed(2)} мс` : "—"}
          </strong>
        </span>

        <span style={{ color: "var(--border-strong)" }}>|</span>

        <span>
          RTT:{" "}
          <strong style={{ color: "var(--text-primary)" }}>
            {rttMs !== null ? `${rttMs.toFixed(1)} мс` : "—"}
          </strong>
        </span>

        <span className="hidden lg:inline" style={{ color: "var(--border-strong)" }}>
          |
        </span>

        <span className="hidden lg:inline">
          WS:{" "}
          <strong style={{ color: "var(--text-primary)" }}>
            {bandwidthMBps.toFixed(2)} МБ/с
          </strong>
        </span>

        <span className="hidden sm:inline" style={{ color: "var(--border-strong)" }}>
          |
        </span>

        <span className="hidden sm:inline">
          Шаг:{" "}
          <strong style={{ color: "var(--text-primary)" }}>
            {telemetry?.step ?? 0}
          </strong>
        </span>
      </div>
    </footer>
  );
}
