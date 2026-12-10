import { useEffect, useRef, useState } from "react";
import type {
  BinaryFrame,
  ColormapId,
  FieldSpec,
  ProbeData,
  ToolMode,
} from "../api/types";
import { COLORMAPS, renderScalarFieldToRgba } from "./colormaps";

interface CanvasViewportProps {
  latestFieldRef: React.MutableRefObject<BinaryFrame | null>;
  latestObstacleRef: React.MutableRefObject<BinaryFrame | null>;
  frameVersion: number;
  colormapId: ColormapId;
  smoothRendering: boolean;
  showObstacle: boolean;
  fieldSpec: FieldSpec | undefined;
  probeData: ProbeData | null;
  toolMode: ToolMode;
  brushRadius: number;
  onBrushStroke: (
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    radius: number,
    erase: boolean,
  ) => void;
  onProbeRequest: (x: number, y: number) => void;
  onProbeLeave: () => void;
}

function formatTick(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 100) return value.toFixed(0);
  if (abs >= 10) return value.toFixed(1);
  if (abs >= 1) return value.toFixed(2);
  if (abs >= 0.01) return value.toFixed(3);
  if (abs === 0) return "0.00";
  return value.toFixed(4);
}

export function CanvasViewport({
  latestFieldRef,
  latestObstacleRef,
  frameVersion,
  colormapId,
  smoothRendering,
  showObstacle,
  fieldSpec,
  probeData,
  toolMode,
  brushRadius,
  onBrushStroke,
  onProbeRequest,
  onProbeLeave,
}: CanvasViewportProps) {
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const imageDataRef = useRef<ImageData | null>(null);
  const lastProbeTimeRef = useRef<number>(0);

  // Active brush drag state
  const dragRef = useRef<{
    active: boolean;
    erase: boolean;
    lastX: number;
    lastY: number;
  }>({ active: false, erase: false, lastX: 0, lastY: 0 });

  const [bounds, setBounds] = useState<{ min: number; max: number; w: number; h: number }>({
    min: 0,
    max: 1,
    w: 384,
    h: 192,
  });
  const [hoverInfo, setHoverInfo] = useState<{
    x: number;
    y: number;
    approxVal: number;
    isSolid: boolean;
  } | null>(null);
  const [brushCursor, setBrushCursor] = useState<{
    cssX: number;
    cssY: number;
    cssRadius: number;
  } | null>(null);

  useEffect(() => {
    const field = latestFieldRef.current;
    const displayCanvas = displayCanvasRef.current;
    if (!field || !displayCanvas) return;

    const { width, height } = field;
    let offscreen = offscreenRef.current;
    if (!offscreen) {
      offscreen = document.createElement("canvas");
      offscreenRef.current = offscreen;
    }
    if (offscreen.width !== width || offscreen.height !== height) {
      offscreen.width = width;
      offscreen.height = height;
      imageDataRef.current = null;
    }

    const offCtx = offscreen.getContext("2d");
    if (!offCtx) return;

    if (!imageDataRef.current) {
      imageDataRef.current = offCtx.createImageData(width, height);
    }

    const obstacleFrame = latestObstacleRef.current;
    const obstacleMask =
      obstacleFrame &&
      obstacleFrame.width === width &&
      obstacleFrame.height === height
        ? obstacleFrame.payload
        : null;

    const cmap = COLORMAPS[colormapId];
    renderScalarFieldToRgba(
      field.payload,
      obstacleMask,
      width,
      height,
      cmap.lut,
      imageDataRef.current.data,
      showObstacle,
    );
    offCtx.putImageData(imageDataRef.current, 0, 0);

    const rect = displayCanvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (displayCanvas.width !== targetW || displayCanvas.height !== targetH) {
      displayCanvas.width = targetW;
      displayCanvas.height = targetH;
    }

    const ctx = displayCanvas.getContext("2d");
    if (!ctx) return;

    ctx.imageSmoothingEnabled = smoothRendering;
    ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, displayCanvas.width, displayCanvas.height);
    ctx.drawImage(offscreen, 0, 0, displayCanvas.width, displayCanvas.height);

    setBounds((prev) =>
      prev.min === field.minVal &&
      prev.max === field.maxVal &&
      prev.w === width &&
      prev.h === height
        ? prev
        : { min: field.minVal, max: field.maxVal, w: width, h: height },
    );
  }, [frameVersion, colormapId, smoothRendering, showObstacle, latestFieldRef, latestObstacleRef]);

  const clientToGrid = (clientX: number, clientY: number) => {
    const field = latestFieldRef.current;
    const canvas = displayCanvasRef.current;
    if (!field || !canvas) return null;

    const rect = canvas.getBoundingClientRect();
    const relX = clientX - rect.left;
    const relY = clientY - rect.top;
    const nx = Math.max(0, Math.min(1, relX / rect.width));
    const ny = Math.max(0, Math.min(1, relY / rect.height));
    const gridX = nx * (field.width - 1);
    const gridY = ny * (field.height - 1);
    const scaleX = rect.width / field.width;
    return {
      gridX,
      gridY,
      col: Math.min(field.width - 1, Math.floor(nx * field.width)),
      row: Math.min(field.height - 1, Math.floor(ny * field.height)),
      cssX: relX,
      cssY: relY,
      scaleX,
      field,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (toolMode === "probe") return;
    e.preventDefault();
    const coords = clientToGrid(e.clientX, e.clientY);
    if (!coords) return;

    e.currentTarget.setPointerCapture(e.pointerId);
    // Right-click always erases even when Brush is active
    const erase = toolMode === "eraser" || e.button === 2;
    dragRef.current = {
      active: true,
      erase,
      lastX: coords.gridX,
      lastY: coords.gridY,
    };
    onBrushStroke(
      coords.gridX,
      coords.gridY,
      coords.gridX,
      coords.gridY,
      brushRadius,
      erase,
    );
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const coords = clientToGrid(e.clientX, e.clientY);
    if (!coords) return;

    if (toolMode === "brush" || toolMode === "eraser") {
      setHoverInfo(null);
      setBrushCursor({
        cssX: coords.cssX,
        cssY: coords.cssY,
        cssRadius: brushRadius * coords.scaleX,
      });

      if (dragRef.current.active) {
        onBrushStroke(
          dragRef.current.lastX,
          dragRef.current.lastY,
          coords.gridX,
          coords.gridY,
          brushRadius,
          dragRef.current.erase,
        );
        dragRef.current.lastX = coords.gridX;
        dragRef.current.lastY = coords.gridY;
      }
      return;
    }

    // Probe mode
    setBrushCursor(null);
    const { col, row, field } = coords;
    const idx = row * field.width + col;
    const rawU8 = field.payload[idx] ?? 0;
    const approxVal = field.minVal + (rawU8 / 255) * (field.maxVal - field.minVal);
    const obs = latestObstacleRef.current;
    const isSolid =
      obs !== null &&
      obs.width === field.width &&
      obs.height === field.height &&
      obs.payload[idx] !== 0;

    setHoverInfo({ x: col, y: field.height - 1 - row, approxVal, isSolid });

    const now = performance.now();
    if (now - lastProbeTimeRef.current > 60) {
      lastProbeTimeRef.current = now;
      onProbeRequest(col, row);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragRef.current.active) {
      dragRef.current.active = false;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  const handlePointerLeave = () => {
    setHoverInfo(null);
    setBrushCursor(null);
    onProbeLeave();
  };

  const cmap = COLORMAPS[colormapId];
  const units = fieldSpec?.units ?? "";
  const ticks = [0, 0.25, 0.5, 0.75, 1].map(
    (t) => bounds.min + t * (bounds.max - bounds.min),
  );

  const hintText =
    toolMode === "brush"
      ? "ЛКМ: рисовать препятствие · ПКМ: ластик"
      : toolMode === "eraser"
        ? "ЛКМ: стирать препятствие"
        : "Вход: слева (Zou–He) · Выход: справа";

  return (
    <div
      className="relative flex shrink-0 flex-col items-center justify-center p-4 select-none lg:min-h-0 lg:flex-1 lg:overflow-hidden lg:p-6"
      style={{ backgroundColor: "var(--bg-stage)" }}
    >
      <div
        className="flex w-full flex-col gap-2.5"
        style={{ maxWidth: "min(1160px, max(480px, calc((100vh - 210px) * 2)))" }}
      >
        {/* Plot Header Caption */}
        <div
          className="flex items-baseline justify-between text-[12px]"
          style={{ color: "var(--text-secondary)" }}
        >
          <div className="flex items-baseline gap-2">
            <span
              className="font-semibold"
              style={{ color: "var(--text-primary)" }}
            >
              {fieldSpec?.label ?? "Поле потока"}
            </span>
            {units && (
              <span className="font-mono-tabular text-[11px]">[{units}]</span>
            )}
            <span
              className="font-mono-tabular text-[11px]"
              style={{ color: "var(--text-muted)" }}
            >
              — {bounds.w} × {bounds.h}
            </span>
          </div>
          <span
            className="font-mono-tabular text-[11px]"
            style={{ color: "var(--text-muted)" }}
          >
            {hintText}
          </span>
        </div>

        {/* Crisp 1px-bordered 2:1 Simulation Plot Frame */}
        <div
          className="relative aspect-[2/1] w-full overflow-hidden rounded-[2px] border"
          style={{
            borderColor: "var(--border-strong)",
            backgroundColor: "var(--bg-surface)",
          }}
        >
          <canvas
            ref={displayCanvasRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            onPointerLeave={handlePointerLeave}
            onContextMenu={(e) => {
              if (toolMode !== "probe") e.preventDefault();
            }}
            className={`block h-full w-full touch-none ${
              toolMode === "probe" ? "cursor-crosshair" : "cursor-none"
            }`}
          />

          {/* Brush / Eraser Circular Outline Cursor */}
          {brushCursor && (toolMode === "brush" || toolMode === "eraser") && (
            <div
              className="pointer-events-none absolute rounded-full border"
              style={{
                left: brushCursor.cssX - brushCursor.cssRadius,
                top: brushCursor.cssY - brushCursor.cssRadius,
                width: brushCursor.cssRadius * 2,
                height: brushCursor.cssRadius * 2,
                borderColor: toolMode === "eraser" ? "#b42318" : "#181a1f",
                borderStyle: toolMode === "eraser" ? "dashed" : "solid",
                boxShadow: "0 0 0 1px rgba(255,255,255,0.85)",
              }}
            />
          )}

          {/* Waiting Overlay */}
          {frameVersion === 0 && (
            <div
              className="absolute inset-0 flex items-center justify-center text-[12px]"
              style={{
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-secondary)",
              }}
            >
              Инициализация 2D LBM солвера на GPU…
            </div>
          )}

          {/* Crisp Matte Engineering Probe Box */}
          {toolMode === "probe" && hoverInfo && (
            <div
              className="font-mono-tabular pointer-events-none absolute top-2.5 left-2.5 rounded-[2px] border px-2.5 py-1.5 text-[11px]"
              style={{
                backgroundColor: "var(--bg-surface)",
                borderColor: "var(--border-strong)",
                color: "var(--text-primary)",
                boxShadow: "0 1px 3px rgba(0,0,0,0.12)",
              }}
            >
              <div className="flex items-center gap-3">
                <span style={{ color: "var(--text-muted)" }}>
                  i=<strong style={{ color: "var(--text-primary)" }}>{hoverInfo.x}</strong>
                </span>
                <span style={{ color: "var(--text-muted)" }}>
                  j=<strong style={{ color: "var(--text-primary)" }}>{hoverInfo.y}</strong>
                </span>
                {hoverInfo.isSolid ? (
                  <span className="font-semibold" style={{ color: "var(--status-warn)" }}>
                    Твёрдое тело
                  </span>
                ) : (
                  <span className="font-semibold">
                    {formatTick(hoverInfo.approxVal)} {units}
                  </span>
                )}
              </div>
              {probeData && !probeData.is_solid && (
                <div
                  className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 border-t pt-1 text-[10px]"
                  style={{
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  <span>|V|={probeData.speed.toFixed(4)}</span>
                  {probeData.ux !== undefined && probeData.uy !== undefined && (
                    <span>
                      u=({probeData.ux.toFixed(3)}, {probeData.uy.toFixed(3)})
                    </span>
                  )}
                  <span>ω={probeData.vorticity.toFixed(4)}</span>
                  <span>Δp={probeData.pressure.toFixed(4)}</span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Scientific 5-Tick Colorbar Scale */}
        <div
          className="rounded-[2px] border px-3 py-2"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border)",
          }}
        >
          <div className="flex items-center gap-3">
            <span
              className="w-16 shrink-0 text-[11px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              {cmap.label}
            </span>
            <div className="flex flex-1 flex-col">
              <div
                className="h-2.5 w-full rounded-[1px] border"
                style={{
                  background: cmap.cssGradient,
                  borderColor: "rgba(0,0,0,0.2)",
                }}
              />
              <div className="mt-1 flex justify-between">
                {ticks.map((val, idx) => (
                  <div key={idx} className="flex flex-col items-center">
                    <span
                      className="mb-0.5 block h-1 w-px"
                      style={{ backgroundColor: "var(--border-strong)" }}
                    />
                    <span
                      className="font-mono-tabular text-[10px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {formatTick(val)}
                      {idx === ticks.length - 1 && units ? ` ${units}` : ""}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
