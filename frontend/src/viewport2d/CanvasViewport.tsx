import { useEffect, useRef, useState } from "react";
import type {
  AppMode,
  BinaryFrame,
  ColormapId,
  FieldSpec,
  PresetId,
  ProbeData,
  SliceAxis,
  ToolMode,
  UnitMapping,
} from "../api/types";
import {
  COLORMAPS,
  dilateFluidIntoSolidRgba,
  renderScalarFieldToRgba,
} from "./colormaps";

interface CanvasViewportProps {
  latestFieldRef: React.MutableRefObject<BinaryFrame | null>;
  latestObstacleRef: React.MutableRefObject<BinaryFrame | null>;
  canvasExportRef: React.MutableRefObject<HTMLCanvasElement | null>;
  paintTriggerRef: React.MutableRefObject<(() => void) | null>;
  hasFrame: boolean;
  dimension?: number;
  sliceAxis?: SliceAxis;
  sliceIndex?: number;
  grid3d?: [number, number, number];
  preset?: PresetId;
  nacaCode?: string;
  aoaDeg?: number;
  sizeRatio?: number;
  centerXRatio?: number;
  centerYRatio?: number;
  hasCustomBrush?: boolean;
  mode: AppMode;
  unitMapping: UnitMapping | undefined;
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
  onSwitchTo3DScene?: () => void;
}

function formatTick(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 1000) return value.toFixed(0);
  if (abs >= 100) return value.toFixed(1);
  if (abs >= 10) return value.toFixed(1);
  if (abs >= 1) return value.toFixed(2);
  if (abs >= 0.01) return value.toFixed(3);
  if (abs === 0) return "0.00";
  return value.toFixed(4);
}

function getDisplayScale(
  mode: AppMode,
  fieldName: string | undefined,
  defaultUnits: string,
  mp: UnitMapping | undefined,
): { factor: number; units: string } {
  if (mode !== "engineering" || !mp || !fieldName) {
    return { factor: 1, units: defaultUnits };
  }
  if (fieldName === "speed") return { factor: mp.vel_scale, units: "м/с" };
  if (fieldName === "pressure") return { factor: mp.pressure_scale, units: "Па" };
  if (fieldName === "vorticity") return { factor: mp.vorticity_scale, units: "1/с" };
  return { factor: 1, units: defaultUnits };
}

function parseNaca4(code: string): [number, number, number] {
  const digits = code.replace(/\D/g, "");
  const clean = digits.length === 4 ? digits : "0012";
  const m = parseInt(clean[0], 10) / 100;
  const p = parseInt(clean[1], 10) / 10;
  const t = Math.max(4, Math.min(35, parseInt(clean.slice(2, 4), 10))) / 100;
  return [m, p, t];
}

/**
 * Draw razor-sharp native-DPR analytical 2D vector obstacle contour matching shapes_2d.py.
 */
function drawVectorObstacle2D(
  ctx: CanvasRenderingContext2D,
  gridW: number,
  gridH: number,
  canvasW: number,
  canvasH: number,
  dpr: number,
  preset: PresetId,
  nacaCode: string,
  aoaDeg: number,
  sizeRatio: number,
  centerXRatio: number,
  centerYRatio: number,
): void {
  if (preset === "empty") return;

  const sx = canvasW / gridW;
  const sy = canvasH / gridH;
  const cxPhys = Math.max(0.12, Math.min(0.75, centerXRatio)) * gridW;
  const cyPhys = Math.max(0.15, Math.min(0.85, centerYRatio)) * gridH;
  const sr = Math.max(0.06, Math.min(0.45, sizeRatio));

  const toCanvasX = (xPhys: number) => xPhys * sx;
  const toCanvasY = (yPhys: number) => (gridH - yPhys) * sy;

  ctx.save();
  ctx.beginPath();

  let chordLe: [number, number] | null = null;
  let chordTe: [number, number] | null = null;

  if (preset === "cylinder") {
    const radius = 0.5 * Math.max(8.0, sr * gridH);
    ctx.ellipse(
      toCanvasX(cxPhys),
      toCanvasY(cyPhys),
      radius * sx,
      radius * sy,
      0,
      0,
      Math.PI * 2,
    );
  } else if (preset === "naca") {
    const chord = Math.max(24.0, sr * gridW * 0.95);
    const [m, p, t] = parseNaca4(nacaCode);
    const nPts = 96;
    const rad = (-aoaDeg * Math.PI) / 180;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);

    const rotToCanvas = (lx: number, ly: number): [number, number] => {
      const px = lx * cosA - ly * sinA + cxPhys;
      const py = lx * sinA + ly * cosA + cyPhys;
      return [toCanvasX(px), toCanvasY(py)];
    };

    const xu = new Float64Array(nPts);
    const yu = new Float64Array(nPts);
    const xl = new Float64Array(nPts);
    const yl = new Float64Array(nPts);

    for (let i = 0; i < nPts; i++) {
      const beta = (Math.PI * i) / (nPts - 1);
      const x = 0.5 * (1 - Math.cos(beta));
      const yt =
        5 *
        t *
        (0.2969 * Math.sqrt(x) -
          0.126 * x -
          0.3516 * x * x +
          0.2843 * x * x * x -
          0.1036 * x * x * x * x);

      let yc = 0;
      let theta = 0;
      if (m > 0 && p > 0 && p < 1) {
        if (x < p) {
          yc = (m / (p * p)) * (2 * p * x - x * x);
          theta = Math.atan(((2 * m) / (p * p)) * (p - x));
        } else {
          const omp = 1 - p;
          yc = (m / (omp * omp)) * (1 - 2 * p + 2 * p * x - x * x);
          theta = Math.atan(((2 * m) / (omp * omp)) * (p - x));
        }
      }

      xu[i] = (x - yt * Math.sin(theta) - 0.25) * chord;
      yu[i] = (yc + yt * Math.cos(theta)) * chord;
      xl[i] = (x + yt * Math.sin(theta) - 0.25) * chord;
      yl[i] = (yc - yt * Math.cos(theta)) * chord;
    }

    const [x0, y0] = rotToCanvas(xu[nPts - 1], yu[nPts - 1]);
    ctx.moveTo(x0, y0);
    for (let i = nPts - 2; i >= 0; i--) {
      const [cxp, cyp] = rotToCanvas(xu[i], yu[i]);
      ctx.lineTo(cxp, cyp);
    }
    for (let i = 1; i < nPts; i++) {
      const [cxp, cyp] = rotToCanvas(xl[i], yl[i]);
      ctx.lineTo(cxp, cyp);
    }
    ctx.closePath();

    chordLe = rotToCanvas(-0.25 * chord, 0);
    chordTe = rotToCanvas(0.75 * chord, 0);
  } else if (preset === "square" || preset === "wedge") {
    const rad = (-aoaDeg * Math.PI) / 180;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);
    let localVerts: Array<[number, number]>;
    if (preset === "square") {
      const half = 0.5 * Math.max(8.0, sr * gridH);
      localVerts = [
        [-half, -half],
        [half, -half],
        [half, half],
        [-half, half],
      ];
    } else {
      const baseH = Math.max(10.0, sr * gridH);
      const len = baseH * 1.45;
      localVerts = [
        [-0.55 * len, 0],
        [0.45 * len, -0.5 * baseH],
        [0.45 * len, 0.5 * baseH],
      ];
    }
    localVerts.forEach(([lx, ly], idx) => {
      const px = lx * cosA - ly * sinA + cxPhys;
      const py = lx * sinA + ly * cosA + cyPhys;
      const cxp = toCanvasX(px);
      const cyp = toCanvasY(py);
      if (idx === 0) ctx.moveTo(cxp, cyp);
      else ctx.lineTo(cxp, cyp);
    });
    ctx.closePath();
  }

  // Matte scientific body fill + crisp dark rim
  ctx.fillStyle = "#444a54";
  ctx.fill();
  ctx.lineWidth = Math.max(1.2, 1.35 * dpr);
  ctx.strokeStyle = "#181b20";
  ctx.lineJoin = "round";
  ctx.stroke();

  // Subtle dashed chord reference line & quarter-chord pivot on NACA airfoils
  if (chordLe && chordTe) {
    ctx.beginPath();
    ctx.setLineDash([3 * dpr, 3 * dpr]);
    ctx.moveTo(chordLe[0], chordLe[1]);
    ctx.lineTo(chordTe[0], chordTe[1]);
    ctx.lineWidth = Math.max(0.8, 0.85 * dpr);
    ctx.strokeStyle = "rgba(241, 245, 249, 0.34)";
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.arc(toCanvasX(cxPhys), toCanvasY(cyPhys), 2.0 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(241, 245, 249, 0.65)";
    ctx.fill();
  }

  ctx.restore();
}

const MASK_EDGE_U32 = (255 << 24) | (32 << 16) | (27 << 8) | 24;
const MASK_FILL_U32 = (255 << 24) | (84 << 16) | (74 << 8) | 68;

function paintObstacleMaskOverlay(
  obsMask: Uint8Array,
  width: number,
  height: number,
  rgbaOut: Uint8ClampedArray,
): void {
  const total = width * height;
  const out32 = new Uint32Array(rgbaOut.buffer, rgbaOut.byteOffset, total);
  for (let i = 0; i < total; i++) {
    if (obsMask[i] === 0) {
      out32[i] = 0;
    } else {
      const row = (i / width) | 0;
      const col = i - row * width;
      const isEdge =
        (col > 0 && obsMask[i - 1] === 0) ||
        (col + 1 < width && obsMask[i + 1] === 0) ||
        (row > 0 && obsMask[i - width] === 0) ||
        (row + 1 < height && obsMask[i + width] === 0);
      out32[i] = isEdge ? MASK_EDGE_U32 : MASK_FILL_U32;
    }
  }
}

export function CanvasViewport({
  latestFieldRef,
  latestObstacleRef,
  canvasExportRef,
  paintTriggerRef,
  hasFrame,
  dimension = 2,
  sliceAxis = "xy",
  sliceIndex,
  grid3d,
  preset = "cylinder",
  nacaCode = "2412",
  aoaDeg = 0,
  sizeRatio = 0.22,
  centerXRatio = 0.28,
  centerYRatio = 0.5,
  hasCustomBrush = false,
  mode,
  unitMapping,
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
  onSwitchTo3DScene,
}: CanvasViewportProps) {
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const imageDataRef = useRef<ImageData | null>(null);
  const obsOffscreenRef = useRef<HTMLCanvasElement | null>(null);
  const obsImageDataRef = useRef<ImageData | null>(null);
  const obsCentroidCacheRef = useRef<{
    payload: Uint8Array | null;
    width: number;
    height: number;
    hasSolid: boolean;
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
  }>({ payload: null, width: 0, height: 0, hasSolid: false, minX: 0, maxX: 0, minY: 0, maxY: 0 });
  const cachedSizeRef = useRef<{ width: number; height: number }>({
    width: 768,
    height: 384,
  });
  const lastProbeTimeRef = useRef<number>(0);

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
    const canvas = displayCanvasRef.current;
    canvasExportRef.current = canvas;
    if (!canvas) return;

    const updateCachedSize = () => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        cachedSizeRef.current = { width: rect.width, height: rect.height };
      }
    };
    updateCachedSize();

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (cr.width > 0 && cr.height > 0) {
          cachedSizeRef.current = { width: cr.width, height: cr.height };
          paintNow.current();
        }
      }
    });
    ro.observe(canvas);

    return () => {
      ro.disconnect();
      canvasExportRef.current = null;
    };
  }, [canvasExportRef]);

  const renderConfigRef = useRef({
    colormapId,
    smoothRendering,
    showObstacle,
    dimension,
    preset,
    nacaCode,
    aoaDeg,
    sizeRatio,
    centerXRatio,
    centerYRatio,
    hasCustomBrush,
  });
  renderConfigRef.current = {
    colormapId,
    smoothRendering,
    showObstacle,
    dimension,
    preset,
    nacaCode,
    aoaDeg,
    sizeRatio,
    centerXRatio,
    centerYRatio,
    hasCustomBrush,
  };

  const paintNow = useRef<() => void>(() => {});
  paintNow.current = () => {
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

    const cfg = renderConfigRef.current;
    const cmap = COLORMAPS[cfg.colormapId];
    let useVectorOverlay =
      cfg.dimension === 2 &&
      cfg.showObstacle &&
      !cfg.hasCustomBrush &&
      cfg.preset !== "empty";

    // Defensive alignment guard: verify the analytical vector contour sits inside the actual
    // backend obstacle mask bounding box so solver/mode transitions can NEVER show a ghost offset.
    if (useVectorOverlay && obstacleMask) {
      const cache = obsCentroidCacheRef.current;
      if (cache.payload !== obstacleMask || cache.width !== width || cache.height !== height) {
        let minCol = width;
        let maxCol = -1;
        let minRow = height;
        let maxRow = -1;
        for (let r = 0; r < height; r++) {
          const rowOff = r * width;
          for (let c = 0; c < width; c++) {
            if (obstacleMask[rowOff + c] !== 0) {
              if (c < minCol) minCol = c;
              if (c > maxCol) maxCol = c;
              if (r < minRow) minRow = r;
              if (r > maxRow) maxRow = r;
            }
          }
        }
        cache.payload = obstacleMask;
        cache.width = width;
        cache.height = height;
        cache.hasSolid = maxCol >= minCol;
        cache.minX = minCol;
        cache.maxX = maxCol + 1;
        cache.minY = height - (maxRow + 1);
        cache.maxY = height - minRow;
      }
      if (!cache.hasSolid) {
        useVectorOverlay = false;
      } else {
        const expCx = Math.max(0.12, Math.min(0.75, cfg.centerXRatio)) * width;
        const expCy = Math.max(0.15, Math.min(0.85, cfg.centerYRatio)) * height;
        // For NACA airfoils the pivot (0.25c) lies inside [minX, maxX]; for symmetric bodies it's the midpoint.
        const pad = Math.max(4.0, width * 0.02);
        const insideBox =
          expCx >= cache.minX - pad &&
          expCx <= cache.maxX + pad &&
          expCy >= cache.minY - pad &&
          expCy <= cache.maxY + pad;
        if (!insideBox) {
          useVectorOverlay = false;
        } else if (cfg.preset !== "naca") {
          const maskCx = 0.5 * (cache.minX + cache.maxX);
          const maskCy = 0.5 * (cache.minY + cache.maxY);
          if (Math.abs(expCx - maskCx) > 4.0 || Math.abs(expCy - maskCy) > 4.0) {
            useVectorOverlay = false;
          }
        }
      }
    }

    // Always render fluid field cleanly (dilating nearest fluid RGB into solid cells)
    // so bilinear upscaling NEVER bleeds gray solid pixels into the fluid boundary layer!
    renderScalarFieldToRgba(
      field.payload,
      obstacleMask,
      width,
      height,
      cmap.lut,
      imageDataRef.current.data,
      false,
    );
    if (obstacleMask && cfg.showObstacle) {
      dilateFluidIntoSolidRgba(
        imageDataRef.current.data,
        obstacleMask,
        width,
        height,
        false,
      );
    }
    offCtx.putImageData(imageDataRef.current, 0, 0);

    // Use ResizeObserver-cached CSS dimensions (zero DOM layout reflow per frame!)
    let cssW = cachedSizeRef.current.width;
    let cssH = cachedSizeRef.current.height;
    if (cssW <= 1 || cssH <= 1) {
      const rect = displayCanvas.getBoundingClientRect();
      cssW = rect.width || width;
      cssH = rect.height || height;
      cachedSizeRef.current = { width: cssW, height: cssH };
    }
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(1, Math.round(cssW * dpr));
    const targetH = Math.max(1, Math.round(cssH * dpr));
    if (displayCanvas.width !== targetW || displayCanvas.height !== targetH) {
      displayCanvas.width = targetW;
      displayCanvas.height = targetH;
    }

    const ctx = displayCanvas.getContext("2d");
    if (!ctx) return;

    ctx.imageSmoothingEnabled = cfg.smoothRendering;
    ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, displayCanvas.width, displayCanvas.height);
    ctx.drawImage(offscreen, 0, 0, displayCanvas.width, displayCanvas.height);

    // Composite crisp Retina vector obstacle OR halo-free mask overlay on top
    if (cfg.showObstacle) {
      if (useVectorOverlay) {
        drawVectorObstacle2D(
          ctx,
          width,
          height,
          displayCanvas.width,
          displayCanvas.height,
          dpr,
          cfg.preset,
          cfg.nacaCode,
          cfg.aoaDeg,
          cfg.sizeRatio,
          cfg.centerXRatio,
          cfg.centerYRatio,
        );
      } else if (obstacleMask) {
        let obsOff = obsOffscreenRef.current;
        if (!obsOff) {
          obsOff = document.createElement("canvas");
          obsOffscreenRef.current = obsOff;
        }
        if (obsOff.width !== width || obsOff.height !== height) {
          obsOff.width = width;
          obsOff.height = height;
          obsImageDataRef.current = null;
        }
        const obsCtx = obsOff.getContext("2d");
        if (obsCtx) {
          if (!obsImageDataRef.current) {
            obsImageDataRef.current = obsCtx.createImageData(width, height);
          }
          paintObstacleMaskOverlay(
            obstacleMask,
            width,
            height,
            obsImageDataRef.current.data,
          );
          obsCtx.putImageData(obsImageDataRef.current, 0, 0);
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(obsOff, 0, 0, displayCanvas.width, displayCanvas.height);
        }
      }
    }

    setBounds((prev) =>
      prev.min === field.minVal &&
      prev.max === field.maxVal &&
      prev.w === width &&
      prev.h === height
        ? prev
        : { min: field.minVal, max: field.maxVal, w: width, h: height },
    );
  };

  useEffect(() => {
    paintTriggerRef.current = () => paintNow.current();
    return () => {
      paintTriggerRef.current = null;
    };
  }, [paintTriggerRef]);

  useEffect(() => {
    paintNow.current();
  }, [
    hasFrame,
    colormapId,
    smoothRendering,
    showObstacle,
    mode,
    dimension,
    preset,
    nacaCode,
    aoaDeg,
    sizeRatio,
    centerXRatio,
    centerYRatio,
    hasCustomBrush,
  ]);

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
  const displayScale = getDisplayScale(
    mode,
    fieldSpec?.name,
    fieldSpec?.units ?? "",
    unitMapping,
  );
  const minDisplay = bounds.min * displayScale.factor;
  const maxDisplay = bounds.max * displayScale.factor;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map(
    (t) => minDisplay + t * (maxDisplay - minDisplay),
  );

  const is3D = dimension === 3;
  const sliceAxisLabel =
    sliceAxis === "xz"
      ? `XZ (y=${sliceIndex ?? 0}/${grid3d?.[1] ?? bounds.h})`
      : sliceAxis === "yz"
        ? `YZ (x=${sliceIndex ?? 0}/${grid3d?.[0] ?? bounds.w})`
        : `XY (z=${sliceIndex ?? 0}/${grid3d?.[2] ?? bounds.h})`;

  const hintText =
    toolMode === "brush"
      ? "ЛКМ: рисовать препятствие · ПКМ: ластик"
      : toolMode === "eraser"
        ? "ЛКМ: стирать препятствие"
        : is3D
          ? `3D-срез ${sliceAxisLabel} · ${mode === "engineering" ? "СИ (м/с, Па, 1/с)" : "Поток +X"}`
          : mode === "engineering"
            ? "Зонд в единицах СИ (м/с, Па, 1/с)"
            : "Поток слева направо (U∞ → +X)";

  const plotAspect = bounds.w / Math.max(1, bounds.h);
  const maxPlotWidth =
    mode === "engineering"
      ? `min(1080px, max(320px, calc((100vh - 385px) * ${plotAspect.toFixed(3)})))`
      : `min(1160px, max(320px, calc((100vh - 210px) * ${plotAspect.toFixed(3)})))`;

  return (
    <div
      className="relative flex shrink-0 flex-col items-center justify-center p-3 select-none lg:min-h-0 lg:flex-1 lg:overflow-hidden lg:px-5 lg:py-3.5"
      style={{ backgroundColor: "var(--bg-stage)" }}
    >
      <div
        className="flex w-full flex-col gap-2"
        style={{ maxWidth: maxPlotWidth }}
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
            {displayScale.units && (
              <span className="font-mono-tabular text-[11px]">
                [{displayScale.units}]
              </span>
            )}
            <span
              className="font-mono-tabular text-[11px]"
              style={{ color: "var(--text-muted)" }}
            >
              — {bounds.w} × {bounds.h}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span
              className="font-mono-tabular text-[11px]"
              style={{ color: "var(--text-muted)" }}
            >
              {hintText}
            </span>
            {is3D && onSwitchTo3DScene && (
              <button
                type="button"
                onClick={onSwitchTo3DScene}
                className="rounded-[3px] border px-2 py-0.5 text-[10.5px] font-medium transition-colors"
                style={{
                  backgroundColor: "var(--accent)",
                  borderColor: "var(--accent)",
                  color: "var(--accent-text)",
                }}
              >
                3D-сцена (Three.js)
              </button>
            )}
          </div>
        </div>

        {/* Crisp 1px-bordered Simulation Plot Frame (dynamic 2:1 or 1:1 for YZ slice) */}
        <div
          className="relative w-full overflow-hidden rounded-[2px] border"
          style={{
            aspectRatio: `${bounds.w} / ${bounds.h}`,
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
          {!hasFrame && (
            <div
              className="absolute inset-0 flex items-center justify-center text-[12px]"
              style={{
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-secondary)",
              }}
            >
              Инициализация 2D солвера на GPU…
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
                  i=<strong style={{ color: "var(--text-primary)" }}>{probeData?.x ?? hoverInfo.x}</strong>
                </span>
                <span style={{ color: "var(--text-muted)" }}>
                  j=<strong style={{ color: "var(--text-primary)" }}>{probeData?.z !== undefined ? probeData.y : hoverInfo.y}</strong>
                </span>
                {probeData?.z !== undefined && (
                  <span style={{ color: "var(--text-muted)" }}>
                    k=<strong style={{ color: "var(--text-primary)" }}>{probeData.z}</strong>
                  </span>
                )}
                {hoverInfo.isSolid ? (
                  <span className="font-semibold" style={{ color: "var(--status-warn)" }}>
                    Твёрдое тело
                  </span>
                ) : (
                  <span className="font-semibold">
                    {formatTick(hoverInfo.approxVal * displayScale.factor)}{" "}
                    {displayScale.units}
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
                  {mode === "engineering" && probeData.speed_si !== undefined ? (
                    <>
                      <span>|V|={probeData.speed_si.toFixed(2)} м/с</span>
                      {probeData.ux_si !== undefined && probeData.uy_si !== undefined && (
                        <span>
                          V=({probeData.ux_si.toFixed(2)}, {probeData.uy_si.toFixed(2)}
                          {probeData.uz_si !== undefined ? `, ${probeData.uz_si.toFixed(2)}` : ""}) м/с
                        </span>
                      )}
                      {probeData.pressure_si !== undefined && (
                        <span>Δp={probeData.pressure_si.toFixed(1)} Па</span>
                      )}
                      {probeData.vorticity_si !== undefined && (
                        <span>ω={probeData.vorticity_si.toFixed(1)} 1/с</span>
                      )}
                    </>
                  ) : (
                    <>
                      <span>|V|={probeData.speed.toFixed(4)}</span>
                      {probeData.ux !== undefined && probeData.uy !== undefined && (
                        <span>
                          u=({probeData.ux.toFixed(3)}, {probeData.uy.toFixed(3)}
                          {probeData.uz !== undefined ? `, ${probeData.uz.toFixed(3)}` : ""})
                        </span>
                      )}
                      <span>ω={probeData.vorticity.toFixed(4)}</span>
                      <span>Δp={probeData.pressure.toFixed(4)}</span>
                    </>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Scientific 5-Tick Colorbar Scale */}
        <div
          className="rounded-[2px] border px-3 py-1.5"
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
                      {idx === ticks.length - 1 && displayScale.units
                        ? ` ${displayScale.units}`
                        : ""}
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
