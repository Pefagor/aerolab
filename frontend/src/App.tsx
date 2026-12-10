import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  BinaryFrame,
  ColormapId,
  ConnectionStatus,
  ProbeData,
  RuntimeInfo,
  SessionState,
  SolverInfo,
  TelemetryMessage,
} from "./api/types";
import { SimWebSocketClient } from "./api/wsClient";
import { ControlPanel } from "./components/ControlPanel";
import { StatusBar } from "./components/StatusBar";
import { type ThemeMode, WorkbenchToolbar } from "./components/WorkbenchToolbar";
import { CanvasViewport } from "./viewport2d/CanvasViewport";

const INITIAL_SESSION_STATE: SessionState = {
  active_field: "speed",
  paused: false,
  target_fps: 60,
  substeps: 1,
  params: {
    flow_speed: 12.0,
    vortex_strength: 1.0,
    shedding_freq: 1.15,
    radius_ratio: 0.115,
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

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [status, setStatus] = useState<ConnectionStatus>("connecting");
  const [runtime, setRuntime] = useState<RuntimeInfo | null>(null);
  const [solver, setSolver] = useState<SolverInfo | null>(null);
  const [sessionState, setSessionState] = useState<SessionState>(INITIAL_SESSION_STATE);
  const [telemetry, setTelemetry] = useState<TelemetryMessage | null>(null);
  const [probeData, setProbeData] = useState<ProbeData | null>(null);

  const [colormapId, setColormapId] = useState<ColormapId>("turbo");
  const [smoothRendering, setSmoothRendering] = useState<boolean>(true);
  const [showObstacle, setShowObstacle] = useState<boolean>(true);

  const [renderFps, setRenderFps] = useState<number>(0);
  const [rttMs, setRttMs] = useState<number | null>(null);
  const [bandwidthMBps, setBandwidthMBps] = useState<number>(0);
  const [frameVersion, setFrameVersion] = useState<number>(0);

  const latestFieldRef = useRef<BinaryFrame | null>(null);
  const latestObstacleRef = useRef<BinaryFrame | null>(null);
  const clientRef = useRef<SimWebSocketClient | null>(null);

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
        setSolver(hello.solver);
        setSessionState(hello.state);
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
        latestObstacleRef.current = frame;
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
        sessionState={sessionState}
        theme={theme}
        onTogglePause={handleTogglePause}
        onStepOnce={handleStepOnce}
        onReset={handleReset}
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
          onProbeRequest={handleProbeRequest}
          onProbeLeave={handleProbeLeave}
        />

        <ControlPanel
          solver={solver}
          runtime={runtime}
          sessionState={sessionState}
          telemetry={telemetry}
          colormapId={colormapId}
          smoothRendering={smoothRendering}
          showObstacle={showObstacle}
          onSelectField={handleSelectField}
          onSelectColormap={setColormapId}
          onResize={handleResize}
          onParamChange={handleParamChange}
          onToggleSmooth={setSmoothRendering}
          onToggleObstacle={setShowObstacle}
        />
      </main>

      <StatusBar
        status={status}
        runtime={runtime}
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
