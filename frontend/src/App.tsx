import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  AppMode,
  BinaryFrame,
  ColormapId,
  ConnectionStatus,
  EngineeringConfig,
  EngineeringPayload,
  HistoryPoint,
  ParticlesFrame,
  ProbeData,
  RuntimeInfo,
  SessionState,
  SolverCatalogItem,
  SolverInfo,
  SurfaceFrame,
  SurfaceMode,
  TelemetryMessage,
  ToolMode,
} from "./api/types";
import {
  type Preset3DUpdatePayload,
  type PresetUpdatePayload,
  SimWebSocketClient,
} from "./api/wsClient";
import { ControlPanel } from "./components/ControlPanel";
import { EngineeringDock } from "./components/EngineeringDock";
import { StatusBar } from "./components/StatusBar";
import { type ThemeMode, WorkbenchToolbar } from "./components/WorkbenchToolbar";
import { CanvasViewport } from "./viewport2d/CanvasViewport";
import { Viewport3D } from "./viewport3d/Viewport3D";

const INITIAL_SESSION_STATE: SessionState = {
  mode: "sandbox",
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
        const t = Math.max(
          0,
          Math.min(1, ((col - x0) * dx + (row - y0) * dy) / segLen2),
        );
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
  const [mode, setMode] = useState<AppMode>("sandbox");
  const [engineering, setEngineering] = useState<EngineeringPayload | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [sessionState, setSessionState] = useState<SessionState>(INITIAL_SESSION_STATE);
  const [telemetry, setTelemetry] = useState<TelemetryMessage | null>(null);
  const [probeData, setProbeData] = useState<ProbeData | null>(null);

  const [colormapId, setColormapId] = useState<ColormapId>("rdbu");
  const [smoothRendering, setSmoothRendering] = useState<boolean>(true);
  const [showObstacle, setShowObstacle] = useState<boolean>(true);
  const [toolMode, setToolMode] = useState<ToolMode>("probe");
  const [brushRadius, setBrushRadius] = useState<number>(6);

  // Stage 6 / Sprint A: Three.js 3D viewport, surface Cp, & STL/OBJ import state
  const [view3DMode, setView3DMode] = useState<"3d" | "slice2d">("3d");
  const [showSlice3D, setShowSlice3D] = useState<boolean>(true);
  const [sliceOpacity3D, setSliceOpacity3D] = useState<number>(0.78);
  const [showParticles3D, setShowParticles3D] = useState<boolean>(true);
  const [showStreamlines3D, setShowStreamlines3D] = useState<boolean>(false);
  const [surfaceMode, setSurfaceMode] = useState<SurfaceMode>("cp");
  const [hasCustomBrush, setHasCustomBrush] = useState<boolean>(false);
  const [meshVersion, setMeshVersion] = useState<number>(1);
  const [customMeshName, setCustomMeshName] = useState<string | null>(null);
  const [meshUploading, setMeshUploading] = useState<boolean>(false);
  const [meshUploadError, setMeshUploadError] = useState<string | null>(null);

  const [renderFps, setRenderFps] = useState<number>(0);
  const [rttMs, setRttMs] = useState<number | null>(null);
  const [bandwidthMBps, setBandwidthMBps] = useState<number>(0);
  const [hasFrame, setHasFrame] = useState<boolean>(false);

  const latestFieldRef = useRef<BinaryFrame | null>(null);
  const latestObstacleRef = useRef<BinaryFrame | null>(null);
  const latestParticlesRef = useRef<ParticlesFrame | null>(null);
  const latestSurfaceRef = useRef<SurfaceFrame | null>(null);
  const canvasExportRef = useRef<HTMLCanvasElement | null>(null);
  const captureTriggerRef = useRef<(() => void) | null>(null);
  const paintTriggerRef = useRef<(() => void) | null>(null);
  const particlesTriggerRef = useRef<(() => void) | null>(null);
  const surfaceTriggerRef = useRef<(() => void) | null>(null);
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
        if (hello.state.mode) {
          setMode(hello.state.mode);
        }
        if (hello.state.engineering) {
          setEngineering(hello.state.engineering);
        }
        if (hello.state.mesh_version !== undefined) {
          setMeshVersion(hello.state.mesh_version);
        }
        if (hello.state.custom_mesh_name !== undefined) {
          setCustomMeshName(hello.state.custom_mesh_name);
        }
        if (hello.state.surface_mode !== undefined) {
          setSurfaceMode(hello.state.surface_mode);
        }
        if (hello.state.has_custom_brush !== undefined) {
          setHasCustomBrush(hello.state.has_custom_brush);
        }
        if (hello.history) {
          setHistory(hello.history);
        }
        if (hello.solver.supports_brush === false) {
          setToolMode("probe");
        }
        if (lastSolverNameRef.current !== hello.solver.name) {
          lastSolverNameRef.current = hello.solver.name;
          if (hello.solver.dimension === 3) {
            setView3DMode("3d");
          }
          const activeSpec = hello.solver.fields.find(
            (f) => f.name === hello.state.active_field,
          );
          if (activeSpec?.default_colormap) {
            setColormapId(activeSpec.default_colormap);
          }
        }
      },
      onStateAck: (state, historyCleared) => {
        setSessionState(state);
        if (state.mode) setMode(state.mode);
        if (state.engineering) setEngineering(state.engineering);
        if (state.mesh_version !== undefined) setMeshVersion(state.mesh_version);
        if (state.custom_mesh_name !== undefined) setCustomMeshName(state.custom_mesh_name);
        if (state.surface_mode !== undefined) setSurfaceMode(state.surface_mode);
        if (state.has_custom_brush !== undefined) setHasCustomBrush(state.has_custom_brush);
        if (historyCleared) setHistory([]);
      },
      onHistoryCleared: () => {
        setHistory([]);
      },
      onFieldFrame: (frame) => {
        latestFieldRef.current = frame;
        paintTriggerRef.current?.();
        setHasFrame((prev) => (prev ? prev : true));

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
        paintTriggerRef.current?.();
      },
      onParticlesFrame: (frame) => {
        latestParticlesRef.current = frame;
        particlesTriggerRef.current?.();
        statsWindowRef.current.bytes += frame.byteLength;
      },
      onSurfaceFrame: (frame) => {
        latestSurfaceRef.current = frame;
        surfaceTriggerRef.current?.();
        statsWindowRef.current.bytes += frame.byteLength;
      },
      onTelemetry: (tel) => {
        setTelemetry(tel);
        if (tel.engineering) {
          setEngineering(tel.engineering);
        }
        if (tel.mesh_version !== undefined) {
          setMeshVersion((prev) => (prev === tel.mesh_version ? prev : tel.mesh_version!));
        }
        if (tel.custom_mesh_name !== undefined) {
          setCustomMeshName(tel.custom_mesh_name);
        }
        if (tel.history_point) {
          const pt = tel.history_point;
          setHistory((prev) => {
            if (prev.length > 0 && prev[prev.length - 1].step === pt.step) {
              return [...prev.slice(0, -1), pt];
            }
            const next = [...prev, pt];
            return next.length > 360 ? next.slice(next.length - 360) : next;
          });
        }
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

  // Gate 3D particle WebSocket streaming on backend when particles or 3D viewport are hidden
  useEffect(() => {
    if (solver?.dimension === 3) {
      clientRef.current?.setParams({
        stream_particles: showParticles3D && view3DMode === "3d",
      });
    }
  }, [solver?.dimension, showParticles3D, view3DMode]);

  const handleChangeSurfaceMode = useCallback((nextMode: SurfaceMode) => {
    setSurfaceMode(nextMode);
    clientRef.current?.setParams({ surface_mode: nextMode });
  }, []);

  const activeFieldSpec = useMemo(
    () => solver?.fields.find((f) => f.name === sessionState.active_field),
    [solver, sessionState.active_field],
  );

  const handleSelectMode = useCallback((nextMode: AppMode) => {
    setMode(nextMode);
    setHistory([]);
    clientRef.current?.setMode(nextMode);
  }, []);

  const handleUpdateEngineering = useCallback(
    (cfg: Partial<EngineeringConfig>, applyBenchmark = false) => {
      if (applyBenchmark) setHasCustomBrush(false);
      setHistory([]);
      clientRef.current?.setEngineering(cfg, applyBenchmark);
    },
    [],
  );

  const handleClearHistory = useCallback(() => {
    setHistory([]);
    clientRef.current?.clearHistory();
  }, []);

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
    setHistory([]);
    clientRef.current?.reset();
  }, []);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "light" ? "dark" : "light"));
  }, []);

  const handleSelectSolver = useCallback((solverName: string) => {
    setRenderFps(0);
    setBandwidthMBps(0);
    setHistory([]);
    latestSurfaceRef.current = null;
    if (solverName === "lbm_3d" || solverName === "stable_3d" || solverName === "panel_2d") {
      setHasCustomBrush(false);
    }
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
    setHasCustomBrush(false);
    setHistory([]);
    clientRef.current?.setPreset(payload);
  }, []);

  const handleSelectPreset3D = useCallback((payload: Preset3DUpdatePayload) => {
    setMeshUploadError(null);
    setSessionState((prev) => ({
      ...prev,
      params: {
        ...prev.params,
        preset_3d: payload.preset_3d,
        ...(payload.naca_code !== undefined ? { naca_code: payload.naca_code } : {}),
        ...(payload.pitch_deg !== undefined ? { pitch_deg: payload.pitch_deg } : {}),
        ...(payload.yaw_deg !== undefined ? { yaw_deg: payload.yaw_deg } : {}),
        ...(payload.roll_deg !== undefined ? { roll_deg: payload.roll_deg } : {}),
        ...(payload.size_ratio !== undefined ? { size_ratio: payload.size_ratio } : {}),
        ...(payload.span_ratio !== undefined ? { span_ratio: payload.span_ratio } : {}),
      },
    }));
    setHistory([]);
    clientRef.current?.setPreset3D(payload);
  }, []);

  const handleUploadMesh3D = useCallback(async (file: File) => {
    setMeshUploading(true);
    setMeshUploadError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const resp = await fetch("/api/3d/upload-mesh", {
        method: "POST",
        body: form,
      });
      const body = (await resp.json()) as {
        status?: string;
        error?: string;
        mesh?: { filename: string; mesh_version: number };
        state?: SessionState;
      };
      if (!resp.ok || body.error) {
        setMeshUploadError(body.error ?? `Ошибка загрузки (${resp.status})`);
        return;
      }
      if (body.state) {
        setSessionState(body.state);
      }
      if (body.mesh) {
        setCustomMeshName(body.mesh.filename);
        setMeshVersion(body.mesh.mesh_version);
      }
      setHistory([]);
    } catch (err) {
      setMeshUploadError(
        err instanceof Error ? err.message : "Сбой при загрузке 3D-модели.",
      );
    } finally {
      setMeshUploading(false);
    }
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
        paintTriggerRef.current?.();
      }
      setHasCustomBrush(true);
      clientRef.current?.brush(x0, y0, x1, y1, radius, erase);
    },
    [],
  );

  const handleClearObstacles = useCallback(() => {
    const obs = latestObstacleRef.current;
    if (obs) {
      obs.payload.fill(0);
      paintTriggerRef.current?.();
    }
    setHasCustomBrush(false);
    setHistory([]);
    clientRef.current?.clearObstacles();
  }, []);

  const handleExportPng = useCallback(() => {
    const srcCanvas = canvasExportRef.current;
    if (!srcCanvas) return;
    captureTriggerRef.current?.();
    const dataUrl = srcCanvas.toDataURL("image/png");
    const link = document.createElement("a");
    const step = telemetry?.step ?? 0;
    link.download = `aerolab_${solver?.name ?? "sim"}_${sessionState.active_field}_step${step}.png`;
    link.href = dataUrl;
    link.click();
  }, [solver?.name, sessionState.active_field, telemetry?.step]);

  const handleResize = useCallback(
    (width: number, height: number, depth?: number) => {
      setHasCustomBrush(false);
      setHistory([]);
      clientRef.current?.resize(width, height, depth);
    },
    [],
  );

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
        mode={mode}
        theme={theme}
        toolMode={toolMode}
        brushRadius={brushRadius}
        onSelectMode={handleSelectMode}
        onTogglePause={handleTogglePause}
        onStepOnce={handleStepOnce}
        onReset={handleReset}
        onSelectTool={setToolMode}
        onSelectBrushRadius={setBrushRadius}
        onClearObstacles={handleClearObstacles}
        onExportPng={handleExportPng}
        onToggleTheme={handleToggleTheme}
      />

      <main className="flex flex-1 flex-col lg:min-h-0 lg:flex-row">
        {/* Center Column: 2D Canvas or 3D Three.js Viewport + Engineering Live Charts Dock */}
        <div className="flex min-w-0 flex-1 flex-col lg:min-h-0">
          {solver?.dimension === 3 && view3DMode === "3d" ? (
            <Viewport3D
              latestFieldRef={latestFieldRef}
              latestObstacleRef={latestObstacleRef}
              latestParticlesRef={latestParticlesRef}
              latestSurfaceRef={latestSurfaceRef}
              canvasExportRef={canvasExportRef}
              captureTriggerRef={captureTriggerRef}
              paintTriggerRef={paintTriggerRef}
              particlesTriggerRef={particlesTriggerRef}
              surfaceTriggerRef={surfaceTriggerRef}
              theme={theme}
              mode={mode}
              unitMapping={engineering?.mapping}
              colormapId={colormapId}
              smoothRendering={smoothRendering}
              fieldSpec={activeFieldSpec}
              grid3d={
                solver.grid_3d ?? [
                  solver.width,
                  solver.height,
                  solver.depth ?? solver.height,
                ]
              }
              sliceAxis={sessionState.params.slice_axis ?? "xy"}
              sliceIndex={
                typeof sessionState.params.slice_index === "number"
                  ? sessionState.params.slice_index
                  : telemetry?.metrics?.slice_index ??
                    Math.round((solver.depth ?? 48) * 0.5)
              }
              meshVersion={meshVersion}
              paused={sessionState.paused}
              uInlet={Number(sessionState.params.u_inlet ?? 0.08)}
              showSlice={showSlice3D}
              sliceOpacity={sliceOpacity3D}
              showObstacle3D={showObstacle}
              surfaceMode={surfaceMode}
              showParticles={showParticles3D}
              showStreamlines={showStreamlines3D}
              onSwitchTo2DSlice={() => setView3DMode("slice2d")}
            />
          ) : (
            <CanvasViewport
              latestFieldRef={latestFieldRef}
              latestObstacleRef={latestObstacleRef}
              canvasExportRef={canvasExportRef}
              paintTriggerRef={paintTriggerRef}
              hasFrame={hasFrame}
              dimension={solver?.dimension ?? 2}
              sliceAxis={sessionState.params.slice_axis ?? "xy"}
              sliceIndex={
                typeof sessionState.params.slice_index === "number"
                  ? sessionState.params.slice_index
                  : telemetry?.metrics?.slice_index
              }
              grid3d={solver?.grid_3d}
              preset={sessionState.params.preset ?? "cylinder"}
              nacaCode={String(sessionState.params.naca_code ?? "2412")}
              aoaDeg={Number(sessionState.params.aoa_deg ?? 0)}
              sizeRatio={Number(sessionState.params.size_ratio ?? 0.22)}
              centerXRatio={Number(sessionState.params.center_x_ratio ?? 0.28)}
              centerYRatio={Number(sessionState.params.center_y_ratio ?? 0.5)}
              hasCustomBrush={hasCustomBrush}
              mode={mode}
              unitMapping={engineering?.mapping}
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
              onSwitchTo3DScene={
                solver?.dimension === 3 ? () => setView3DMode("3d") : undefined
              }
            />
          )}

          {mode === "engineering" && (
            <EngineeringDock
              history={history}
              telemetry={telemetry}
              dimension={solver?.dimension ?? 2}
              forceUnits={engineering?.mapping.force_units}
              onClearHistory={handleClearHistory}
            />
          )}
        </div>

        <ControlPanel
          availableSolvers={availableSolvers}
          solver={solver}
          runtime={runtime}
          mode={mode}
          engineering={engineering}
          sessionState={sessionState}
          telemetry={telemetry}
          colormapId={colormapId}
          smoothRendering={smoothRendering}
          showObstacle={showObstacle}
          showSlice3D={showSlice3D}
          sliceOpacity3D={sliceOpacity3D}
          showParticles3D={showParticles3D}
          showStreamlines3D={showStreamlines3D}
          surfaceMode={surfaceMode}
          customMeshName={customMeshName}
          meshUploading={meshUploading}
          meshUploadError={meshUploadError}
          onSelectSolver={handleSelectSolver}
          onSelectField={handleSelectField}
          onSelectColormap={setColormapId}
          onSelectPreset={handleSelectPreset}
          onSelectPreset3D={handleSelectPreset3D}
          onUploadMesh3D={handleUploadMesh3D}
          onUpdateEngineering={handleUpdateEngineering}
          onResize={handleResize}
          onParamChange={handleParamChange}
          onToggleSmooth={setSmoothRendering}
          onToggleObstacle={setShowObstacle}
          onToggleSlice3D={setShowSlice3D}
          onChangeSliceOpacity3D={setSliceOpacity3D}
          onToggleParticles3D={setShowParticles3D}
          onToggleStreamlines3D={setShowStreamlines3D}
          onChangeSurfaceMode={handleChangeSurfaceMode}
        />
      </main>

      <StatusBar
        status={status}
        runtime={runtime}
        solver={solver}
        mode={mode}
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
