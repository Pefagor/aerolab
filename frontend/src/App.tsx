import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  BinaryFrame,
  ColormapId,
  ConnectionStatus,
  ProbeData,
  RuntimeInfo,
  SessionState,
  SolverCatalogItem,
  SolverInfo,
  TelemetryMessage,
  ToolMode,
} from "./api/types";
import { type PresetUpdatePayload, SimWebSocketClient } from "./api/wsClient";
import { ControlPanel } from "./components/ControlPanel";
import { StatusBar } from "./components/StatusBar";
import { type ThemeMode, WorkbenchToolbar } from "./components/WorkbenchToolbar";
import { CanvasViewport } from "./viewport2d/CanvasViewport";

const INITIAL_SESSION_STATE: SessionState = {
  active_field: "vorticity",
  paused: false,
  target_fps: 60,
  substeps: 8,
  params: {
    u_inlet: 0.085,
    viscosity: 0.02,
    smoke_lines: 9,
    preset: "cylinder",
    naca_code: "2412",
    aoa_deg: 0.0,
    size_ratio: 0.22,
  },
};

function getInitialTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem("aerolab-theme");
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // Ignore storage errors
  }
  return "light";
}

function paintLocalCapsule(
  mask: Uint8Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  erase: boolean,
): void {
  const r2 = radius * radius;
  const minX = Math.max(4, Math.floor(Math.min(x0, x1) - radius));
  const maxX = Math.min(width - 5, Math.ceil(Math.max(x0, x1) + radius));
  const minY = Math.max(2, Math.floor(Math.min(y0, y1) - radius));
  const maxY = Math.min(height - 3, Math.ceil(Math.max(y0, y1) + radius));

  const dx = x1 - x0;
  const dy = y1 - y0;
  const segLen2 = dx * dx + dy * dy;
  const val = erase ? 0 : 1;

  for (let row = minY; row <= maxY; row++) {
    const rowOff = row * width;
    for (let col = minX; col <= maxX; col++) {
      let dist2: number;
      if (segLen2 < 1e-6) {
        const ox = col - x0;
        const oy = row - y0;
        dist2 = ox * ox + oy * oy;
      } else {
        const t = Math.max(0, Math.min(1, ((col - x0) * dx + (row - y0) * dy) / segLen2));
        const px = x0 + t * dx;
        const py = y0 + t * dy;
        const ox = col - px;
        const oy = row - py;
        dist2 = ox * ox + oy * oy;
      }
      if (dist2 <= r2) {
        mask[rowOff + col] = val;
      }
    }
  }
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [status, setStatus] = useState<ConnectionStatus>("connecting");
  const [runtime, setRuntime] = useState<RuntimeInfo | null>(null);
  const [availableSolvers, setAvailableSolvers] = useState<SolverCatalogItem[]>([]);
  const [solver, setSolver] = useState<SolverInfo | null>(null);
  const [sessionState, setSessionState] = useState<SessionState>(INITIAL_SESSION_STATE);
  const [telemetry, setTelemetry] = useState<TelemetryMessage | null>(null);
  const [probeData, setProbeData] = useState<ProbeData | null>(null);

  const [colormapId, setColormapId] = useState<ColormapId>("rdbu");
  const [smoothRendering, setSmoothRendering] = useState<boolean>(true);
  const [showObstacle, setShowObstacle] = useState<boolean>(true);
  const [toolMode, setToolMode] = useState<ToolMode>("probe");
  const [brushRadius, setBrushRadius] = useState<number>(6);

  const [renderFps, setRenderFps] = useState<number>(0);
  const [rttMs, setRttMs] = useState<number | null>(null);
  const [bandwidthMBps, setBandwidthMBps] = useState<number>(0);
  const [frameVersion, setFrameVersion] = useState<number>(0);

  const latestFieldRef = useRef<BinaryFrame | null>(null);
  const latestObstacleRef = useRef<BinaryFrame | null>(null);
  const clientRef = useRef<SimWebSocketClient | null>(null);
  const lastSolverNameRef = useRef<string>("");

  const statsWindowRef = useRef({
    lastTick: performance.now(),
    frames: 0,
    bytes: 0,
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem("aerolab-theme", theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    const client = new SimWebSocketClient({
      onStatus: setStatus,
      onHello: (hello) => {
        setRuntime(hello.runtime);
        if (hello.available_solvers) {
          setAvailableSolvers(hello.available_solvers);
        }
        setSolver(hello.solver);
        setSessionState(hello.state);
        if (hello.solver.supports_brush === false) {
          setToolMode("probe");
        }
        if (lastSolverNameRef.current !== hello.solver.name) {
          lastSolverNameRef.current = hello.solver.name;
          const activeSpec = hello.solver.fields.find(
            (f) => f.name === hello.state.active_field,
          );
          if (activeSpec?.default_colormap) {
            setColormapId(activeSpec.default_colormap);
          }
        }
      },
      onStateAck: (state) => {
        setSessionState(state);
      },
      onFieldFrame: (frame) => {
        latestFieldRef.current = frame;
        setFrameVersion((v) => v + 1);

        const stats = statsWindowRef.current;
        stats.frames += 1;
        stats.bytes += frame.byteLength;
        const now = performance.now();
        const elapsedSec = (now - stats.lastTick) / 1000;
        if (elapsedSec >= 0.4) {
          setRenderFps(stats.frames / elapsedSec);
          setBandwidthMBps(stats.bytes / (1024 * 1024) / elapsedSec);
          stats.frames = 0;
          stats.bytes = 0;
          stats.lastTick = now;
        }
      },
      onObstacleFrame: (frame) => {
        latestObstacleRef.current = {
          ...frame,
          payload: new Uint8Array(frame.payload),
        };
        setFrameVersion((v) => v + 1);
      },
      onTelemetry: (tel) => {
        setTelemetry(tel);
        if (tel.paused) {
          setRenderFps(0);
          setBandwidthMBps(0);
        }
      },
      onProbeResult: setProbeData,
      onRtt: setRttMs,
    });

    clientRef.current = client;
    client.connect();

    return () => {
      client.disconnect();
      clientRef.current = null;
    };
  }, []);

  const activeFieldSpec = useMemo(
    () => solver?.fields.find((f) => f.name === sessionState.active_field),
    [solver, sessionState.active_field],
  );

  const handleTogglePause = useCallback(() => {
    const nextPaused = !sessionState.paused;
    setSessionState((prev) => ({ ...prev, paused: nextPaused }));
    clientRef.current?.setParams({ paused: nextPaused });
  }, [sessionState.paused]);

  const handleStepOnce = useCallback(() => {
    setSessionState((prev) => ({ ...prev, paused: true }));
    clientRef.current?.stepOnce();
  }, []);

  const handleReset = useCallback(() => {
    clientRef.current?.reset();
  }, []);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "light" ? "dark" : "light"));
  }, []);

  const handleSelectSolver = useCallback((solverName: string) => {
    setRenderFps(0);
    setBandwidthMBps(0);
    clientRef.current?.setSolver(solverName);
  }, []);

  const handleSelectField = useCallback(
    (fieldName: string) => {
      setSessionState((prev) => ({ ...prev, active_field: fieldName }));
      const spec = solver?.fields.find((f) => f.name === fieldName);
      if (spec?.default_colormap) {
        setColormapId(spec.default_colormap);
      }
      clientRef.current?.setParams({ active_field: fieldName });
    },
    [solver],
  );

  const handleSelectPreset = useCallback((payload: PresetUpdatePayload) => {
    setSessionState((prev) => ({
      ...prev,
      params: {
        ...prev.params,
        preset: payload.preset,
        ...(payload.naca_code !== undefined ? { naca_code: payload.naca_code } : {}),
        ...(payload.aoa_deg !== undefined ? { aoa_deg: payload.aoa_deg } : {}),
        ...(payload.size_ratio !== undefined ? { size_ratio: payload.size_ratio } : {}),
      },
    }));
    clientRef.current?.setPreset(payload);
  }, []);

  const handleBrushStroke = useCallback(
    (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      radius: number,
      erase: boolean,
    ) => {
      const obs = latestObstacleRef.current;
      if (obs) {
        paintLocalCapsule(obs.payload, obs.width, obs.height, x0, y0, x1, y1, radius, erase);
        setFrameVersion((v) => v + 1);
      }
      clientRef.current?.brush(x0, y0, x1, y1, radius, erase);
    },
    [],
  );

  const handleClearObstacles = useCallback(() => {
    const obs = latestObstacleRef.current;
    if (obs) {
      obs.payload.fill(0);
      setFrameVersion((v) => v + 1);
    }
    clientRef.current?.clearObstacles();
  }, []);

  const handleResize = useCallback((width: number, height: number) => {
    clientRef.current?.resize(width, height);
  }, []);

  const handleParamChange = useCallback(
    (patch: Record<string, number | boolean | string>) => {
      setSessionState((prev) => {
        const next: SessionState = {
          ...prev,
          params: { ...prev.params },
        };
        for (const [k, v] of Object.entries(patch)) {
          if (k === "target_fps" && typeof v === "number") {
            next.target_fps = v;
          } else if (k === "substeps" && typeof v === "number") {
            next.substeps = v;
          } else {
            next.params[k] = v;
          }
        }
        return next;
      });
      clientRef.current?.setParams(patch);
    },
    [],
  );

  const handleProbeRequest = useCallback((x: number, y: number) => {
    clientRef.current?.probe(x, y);
  }, []);

  const handleProbeLeave = useCallback(() => {
    setProbeData(null);
  }, []);

  return (
    <div
      className="flex min-h-screen flex-col lg:h-screen lg:overflow-hidden"
      style={{
        backgroundColor: "var(--bg-app)",
        color: "var(--text-primary)",
      }}
    >
      <WorkbenchToolbar
        status={status}
        runtime={runtime}
        solver={solver}
        sessionState={sessionState}
        theme={theme}
        toolMode={toolMode}
        brushRadius={brushRadius}
        onTogglePause={handleTogglePause}
        onStepOnce={handleStepOnce}
        onReset={handleReset}
        onSelectTool={setToolMode}
        onSelectBrushRadius={setBrushRadius}
        onClearObstacles={handleClearObstacles}
        onToggleTheme={handleToggleTheme}
      />

      <main className="flex flex-1 flex-col lg:min-h-0 lg:flex-row">
        <CanvasViewport
          latestFieldRef={latestFieldRef}
          latestObstacleRef={latestObstacleRef}
          frameVersion={frameVersion}
          colormapId={colormapId}
          smoothRendering={smoothRendering}
          showObstacle={showObstacle}
          fieldSpec={activeFieldSpec}
          probeData={probeData}
          toolMode={toolMode}
          brushRadius={brushRadius}
          onBrushStroke={handleBrushStroke}
          onProbeRequest={handleProbeRequest}
          onProbeLeave={handleProbeLeave}
        />

        <ControlPanel
          availableSolvers={availableSolvers}
          solver={solver}
          runtime={runtime}
          sessionState={sessionState}
          telemetry={telemetry}
          colormapId={colormapId}
          smoothRendering={smoothRendering}
          showObstacle={showObstacle}
          onSelectSolver={handleSelectSolver}
          onSelectField={handleSelectField}
          onSelectColormap={setColormapId}
          onSelectPreset={handleSelectPreset}
          onResize={handleResize}
          onParamChange={handleParamChange}
          onToggleSmooth={setSmoothRendering}
          onToggleObstacle={setShowObstacle}
        />
      </main>

      <StatusBar
        status={status}
        runtime={runtime}
        solver={solver}
        renderFps={renderFps}
        rttMs={rttMs}
        bandwidthMBps={bandwidthMBps}
        telemetry={telemetry}
        gridWidth={solver?.width ?? 384}
        gridHeight={solver?.height ?? 192}
      />
    </div>
  );
}

export default App;
