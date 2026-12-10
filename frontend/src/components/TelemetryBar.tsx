import { Activity, Cpu, Gauge, Radio, Wifi, WifiOff, Wind } from "lucide-react";
import type { ConnectionStatus, RuntimeInfo, TelemetryMessage } from "../api/types";

interface TelemetryBarProps {
  status: ConnectionStatus;
  runtime: RuntimeInfo | null;
  renderFps: number;
  rttMs: number | null;
  bandwidthMBps: number;
  telemetry: TelemetryMessage | null;
}

export function TelemetryBar({
  status,
  runtime,
  renderFps,
  rttMs,
  bandwidthMBps,
  telemetry,
}: TelemetryBarProps) {
  const isConnected = status === "connected";

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/90 bg-slate-950/90 px-4 py-2.5 backdrop-blur-md">
      {/* Brand + Stage Badge */}
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400 ring-1 ring-sky-400/30">
          <Wind className="h-4.5 w-4.5" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-sm font-semibold tracking-tight text-slate-100">
              AeroLab
            </h1>
            <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[10px] font-medium text-sky-300">
              Этап 1 · GPU Stream
            </span>
          </div>
          <p className="text-[11px] text-slate-400">
            2D/3D Aerodynamics Lab · Taichi + Binary WebSocket
          </p>
        </div>
      </div>

      {/* Live Telemetry Metrics */}
      <div className="flex flex-wrap items-center gap-2">
        {/* Hardware Backend Pill */}
        <div
          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium ${
            runtime?.is_gpu
              ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
              : "border-amber-500/35 bg-amber-500/10 text-amber-300"
          }`}
          title={
            runtime
              ? `Taichi ${runtime.taichi_version} · Python ${runtime.python_version} (${runtime.machine})`
              : "Определение бэкенда..."
          }
        >
          <Cpu className="h-3.5 w-3.5" />
          <span>{runtime ? runtime.device_label : "Ожидание GPU..."}</span>
        </div>

        {/* FPS */}
        <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1 font-mono text-xs">
          <Gauge className="h-3.5 w-3.5 text-sky-400" />
          <span className="text-slate-400">FPS</span>
          <span className="font-semibold text-slate-100">
            {renderFps.toFixed(0)}
          </span>
          {telemetry && (
            <span className="text-[10px] text-slate-500">
              / {telemetry.server_fps.toFixed(0)} srv
            </span>
          )}
        </div>

        {/* GPU Compute Time */}
        <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1 font-mono text-xs">
          <Activity className="h-3.5 w-3.5 text-violet-400" />
          <span className="text-slate-400">GPU</span>
          <span className="font-semibold text-slate-100">
            {telemetry ? `${telemetry.compute_ms.toFixed(2)} мс` : "—"}
          </span>
        </div>

        {/* WebSocket RTT */}
        <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1 font-mono text-xs">
          <Radio className="h-3.5 w-3.5 text-cyan-400" />
          <span className="text-slate-400">RTT</span>
          <span className="font-semibold text-slate-100">
            {rttMs !== null ? `${rttMs.toFixed(1)} мс` : "—"}
          </span>
        </div>

        {/* Bandwidth */}
        <div className="hidden items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1 font-mono text-xs sm:flex">
          <span className="text-slate-400">WS</span>
          <span className="font-semibold text-slate-100">
            {bandwidthMBps.toFixed(2)} МБ/с
          </span>
        </div>

        {/* Connection status */}
        <div
          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium ${
            isConnected
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
              : "border-rose-500/30 bg-rose-500/10 text-rose-300"
          }`}
        >
          {isConnected ? (
            <Wifi className="h-3.5 w-3.5" />
          ) : (
            <WifiOff className="h-3.5 w-3.5" />
          )}
          <span>
            {status === "connected"
              ? "Подключено"
              : status === "reconnecting"
                ? "Переподключение..."
                : "Подключение..."}
          </span>
        </div>
      </div>
    </header>
  );
}
