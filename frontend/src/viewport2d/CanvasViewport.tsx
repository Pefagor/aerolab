import { useEffect, useRef, useState } from "react";
import type { BinaryFrame, ColormapId, FieldSpec, ProbeData } from "../api/types";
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
  onProbeRequest: (x: number, y: number) => void;
  onProbeLeave: () => void;
}

function formatBound(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 100) return value.toFixed(0);
  if (abs >= 10) return value.toFixed(1);
  return value.toFixed(2);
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
  onProbeRequest,
  onProbeLeave,
}: CanvasViewportProps) {
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const imageDataRef = useRef<ImageData | null>(null);
  const lastProbeTimeRef = useRef<number>(0);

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

    // Sync display canvas pixel dimensions to crisp container DPR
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

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const field = latestFieldRef.current;
    const canvas = displayCanvasRef.current;
    if (!field || !canvas) return;

    const rect = canvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const col = Math.min(field.width - 1, Math.floor(nx * field.width));
    const row = Math.min(field.height - 1, Math.floor(ny * field.height));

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

  const handleMouseLeave = () => {
    setHoverInfo(null);
    onProbeLeave();
  };

  const cmap = COLORMAPS[colormapId];
  const midVal = (bounds.min + bounds.max) * 0.5;
  const units = fieldSpec?.units ?? "";

  return (
    <div className="relative flex shrink-0 flex-col items-center justify-center bg-[radial-gradient(circle_at_center,_#0f172a_0%,_#020617_100%)] p-4 lg:min-h-0 lg:flex-1 lg:overflow-hidden lg:p-6">
      {/* Subtle wind tunnel container */}
      <div className="relative flex w-full max-w-6xl flex-col gap-3">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <div className="flex items-center gap-2">
            <span className="inline-block h-2 w-2 rounded-full bg-sky-400/80" />
            <span className="font-medium text-slate-200">
              {fieldSpec?.label ?? "Поле потока"}
            </span>
            <span className="text-slate-500">·</span>
            <span className="font-mono text-slate-400">
              {bounds.w} × {bounds.h} ({(bounds.w * bounds.h).toLocaleString("ru-RU")} ячеек)
            </span>
          </div>
          <div className="font-mono text-[11px] text-slate-400">
            Направление потока → X
          </div>
        </div>

        {/* 2:1 Wind Tunnel Aspect Frame */}
        <div className="relative aspect-[2/1] w-full overflow-hidden rounded-xl border border-slate-800 bg-slate-950 shadow-2xl shadow-black/60 ring-1 ring-white/5">
          <canvas
            ref={displayCanvasRef}
            onMouseMove={handleMouseMove}
            onMouseLeave={handleMouseLeave}
            className="h-full w-full cursor-crosshair block"
          />

          {/* Waiting state overlay */}
          {frameVersion === 0 && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-slate-950/85 backdrop-blur-xs">
              <div className="h-6 w-6 animate-spin rounded-full border-2 border-sky-400 border-t-transparent" />
              <span className="text-xs font-medium text-slate-300">
                Подключение к GPU-потоку AeroLab...
              </span>
            </div>
          )}

          {/* Live Hover Probe HUD */}
          {hoverInfo && (
            <div className="pointer-events-none absolute top-3 left-3 rounded-lg border border-slate-700/80 bg-slate-950/85 px-3 py-2 font-mono text-[11px] text-slate-200 shadow-lg backdrop-blur-md">
              <div className="flex items-center gap-3 text-slate-400">
                <span>
                  x=<strong className="text-slate-100">{hoverInfo.x}</strong>
                </span>
                <span>
                  y=<strong className="text-slate-100">{hoverInfo.y}</strong>
                </span>
                {hoverInfo.isSolid ? (
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-amber-300">
                    ПРЕПЯТСТВИЕ
                  </span>
                ) : (
                  <span className="text-sky-300">
                    {formatBound(hoverInfo.approxVal)} {units}
                  </span>
                )}
              </div>
              {probeData && !probeData.is_solid && (
                <div className="mt-1 flex items-center gap-3 border-t border-slate-800 pt-1 text-[10px] text-slate-300">
                  <span>|V|={probeData.speed.toFixed(2)} м/с</span>
                  <span>ω={probeData.vorticity.toFixed(2)} 1/с</span>
                  <span>Δp={probeData.pressure.toFixed(1)} Па</span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Scientific Colorbar Legend */}
        <div className="flex items-center gap-4 rounded-xl border border-slate-800/80 bg-slate-900/60 px-4 py-2.5 backdrop-blur-xs">
          <span className="text-xs font-medium text-slate-300 whitespace-nowrap">
            {cmap.label}
          </span>
          <div className="flex flex-1 flex-col gap-1">
            <div
              className="h-2.5 w-full rounded-full ring-1 ring-white/10"
              style={{ background: cmap.cssGradient }}
            />
            <div className="flex justify-between font-mono text-[11px] text-slate-400">
              <span>
                {formatBound(bounds.min)} {units}
              </span>
              <span>
                {formatBound(midVal)} {units}
              </span>
              <span>
                {formatBound(bounds.max)} {units}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
