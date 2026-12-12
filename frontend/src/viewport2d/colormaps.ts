import type { ColormapId } from "../api/types";

export interface ColormapDefinition {
  id: ColormapId;
  label: string;
  lut: Uint8ClampedArray; // 256 * 4 RGBA bytes
  lutU32: Uint32Array; // 256 packed RGBA uint32 entries
  lutLinearRgb: Float32Array; // 256 * 3 linear-sRGB floats for Three.js vertex colors
  cssGradient: string;
}

type RGBStop = [number, number, number, number]; // [t in 0..1, r, g, b]

function srgbByteToLinear(v: number): number {
  const c = v / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function buildLinearRgbLut(lut: Uint8ClampedArray): Float32Array {
  const out = new Float32Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    out[i * 3] = srgbByteToLinear(lut[i * 4]);
    out[i * 3 + 1] = srgbByteToLinear(lut[i * 4 + 1]);
    out[i * 3 + 2] = srgbByteToLinear(lut[i * 4 + 2]);
  }
  return out;
}

function makeColormap(
  id: ColormapId,
  label: string,
  stops: RGBStop[],
): ColormapDefinition {
  const lut = buildLut(stops);
  return {
    id,
    label,
    lut,
    lutU32: new Uint32Array(lut.buffer),
    lutLinearRgb: buildLinearRgbLut(lut),
    cssGradient: stopsToCss(stops),
  };
}

function buildLut(stops: RGBStop[]): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const local = (t - s0[0]) / span;
    const idx = i * 4;
    lut[idx] = Math.round(s0[1] + (s1[1] - s0[1]) * local);
    lut[idx + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * local);
    lut[idx + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * local);
    lut[idx + 3] = 255;
  }
  return lut;
}

function stopsToCss(stops: RGBStop[]): string {
  const parts = stops.map(
    ([t, r, g, b]) => `rgb(${r}, ${g}, ${b}) ${(t * 100).toFixed(0)}%`,
  );
  return `linear-gradient(to right, ${parts.join(", ")})`;
}

const TURBO_STOPS: RGBStop[] = [
  [0.0, 48, 18, 59],
  [0.14, 68, 84, 196],
  [0.28, 42, 157, 244],
  [0.44, 34, 214, 172],
  [0.58, 149, 240, 82],
  [0.72, 245, 199, 55],
  [0.86, 243, 102, 29],
  [1.0, 122, 4, 3],
];

const VIRIDIS_STOPS: RGBStop[] = [
  [0.0, 68, 1, 84],
  [0.2, 59, 82, 139],
  [0.4, 33, 145, 140],
  [0.65, 94, 201, 98],
  [0.85, 189, 223, 38],
  [1.0, 253, 231, 37],
];

const RDBU_STOPS: RGBStop[] = [
  [0.0, 10, 47, 117],
  [0.22, 37, 116, 196],
  [0.42, 146, 197, 222],
  [0.5, 242, 245, 248],
  [0.58, 244, 165, 130],
  [0.78, 214, 48, 49],
  [1.0, 103, 0, 31],
];

const INFERNO_STOPS: RGBStop[] = [
  [0.0, 0, 0, 4],
  [0.2, 59, 15, 112],
  [0.42, 140, 41, 129],
  [0.64, 222, 73, 104],
  [0.84, 254, 159, 109],
  [1.0, 252, 253, 191],
];

const SMOKE_STOPS: RGBStop[] = [
  [0.0, 8, 13, 24],
  [0.25, 20, 38, 62],
  [0.5, 56, 98, 134],
  [0.75, 148, 202, 226],
  [1.0, 240, 249, 255],
];

export const COLORMAPS: Record<ColormapId, ColormapDefinition> = {
  turbo: makeColormap("turbo", "Turbo", TURBO_STOPS),
  viridis: makeColormap("viridis", "Viridis", VIRIDIS_STOPS),
  rdbu: makeColormap("rdbu", "RdBu (±)", RDBU_STOPS),
  inferno: makeColormap("inferno", "Inferno", INFERNO_STOPS),
  smoke: makeColormap("smoke", "Smoke", SMOKE_STOPS),
};

export const COLORMAP_LIST: ColormapDefinition[] = [
  COLORMAPS.turbo,
  COLORMAPS.viridis,
  COLORMAPS.rdbu,
  COLORMAPS.inferno,
  COLORMAPS.smoke,
];

const SOLID_EDGE_U32 = (255 << 24) | (36 << 16) | (31 << 8) | 28;
const SOLID_FILL_U32 = (255 << 24) | (84 << 16) | (74 << 8) | 68;

/**
 * Paint a normalized uint8 scalar field into an RGBA ImageData buffer using a
 * precomputed 256-entry LUT (Uint32 fast path), with optional solid obstacle shading.
 */
export function renderScalarFieldToRgba(
  scalarU8: Uint8Array,
  obstacleU8: Uint8Array | null,
  width: number,
  height: number,
  lut: Uint8ClampedArray,
  rgbaOut: Uint8ClampedArray | Uint8Array,
  showObstacle: boolean,
): void {
  const total = width * height;
  const hasMask = showObstacle && obstacleU8 !== null && obstacleU8.length === total;

  if ((rgbaOut.byteOffset & 3) === 0 && (lut.byteOffset & 3) === 0) {
    const out32 = new Uint32Array(rgbaOut.buffer, rgbaOut.byteOffset, total);
    const lut32 = new Uint32Array(lut.buffer, lut.byteOffset, 256);

    if (!hasMask) {
      for (let i = 0; i < total; i++) {
        out32[i] = lut32[scalarU8[i]];
      }
      return;
    }

    for (let i = 0; i < total; i++) {
      if (obstacleU8[i] !== 0) {
        const row = (i / width) | 0;
        const col = i - row * width;
        const isEdge =
          (col > 0 && obstacleU8[i - 1] === 0) ||
          (col + 1 < width && obstacleU8[i + 1] === 0) ||
          (row > 0 && obstacleU8[i - width] === 0) ||
          (row + 1 < height && obstacleU8[i + width] === 0);
        out32[i] = isEdge ? SOLID_EDGE_U32 : SOLID_FILL_U32;
      } else {
        out32[i] = lut32[scalarU8[i]];
      }
    }
    return;
  }

  for (let i = 0; i < total; i++) {
    const outIdx = i * 4;
    if (hasMask && obstacleU8[i] !== 0) {
      const row = (i / width) | 0;
      const col = i - row * width;
      const isEdge =
        (col > 0 && obstacleU8[i - 1] === 0) ||
        (col + 1 < width && obstacleU8[i + 1] === 0) ||
        (row > 0 && obstacleU8[i - width] === 0) ||
        (row + 1 < height && obstacleU8[i + width] === 0);

      if (isEdge) {
        rgbaOut[outIdx] = 28;
        rgbaOut[outIdx + 1] = 31;
        rgbaOut[outIdx + 2] = 36;
        rgbaOut[outIdx + 3] = 255;
      } else {
        rgbaOut[outIdx] = 68;
        rgbaOut[outIdx + 1] = 74;
        rgbaOut[outIdx + 2] = 84;
        rgbaOut[outIdx + 3] = 255;
      }
      continue;
    }

    const lutIdx = scalarU8[i] * 4;
    rgbaOut[outIdx] = lut[lutIdx];
    rgbaOut[outIdx + 1] = lut[lutIdx + 1];
    rgbaOut[outIdx + 2] = lut[lutIdx + 2];
    rgbaOut[outIdx + 3] = 255;
  }
}

/**
 * Dilate nearest fluid RGB values into 1-ring solid pixels so bilinear texture/canvas
 * upsampling never bleeds dark/gray interior pixels into the boundary layer.
 * When `zeroAlphaInSolid` is true (3D slice plane), solid alpha is zeroed after RGB dilation.
 */
export function dilateFluidIntoSolidRgba(
  rgba: Uint8ClampedArray | Uint8Array,
  obstacleU8: Uint8Array,
  width: number,
  height: number,
  zeroAlphaInSolid: boolean,
): void {
  const total = width * height;
  if (obstacleU8.length !== total) return;

  for (let row = 0; row < height; row++) {
    const rowOff = row * width;
    for (let col = 0; col < width; col++) {
      const idx = rowOff + col;
      if (obstacleU8[idx] === 0) continue;

      let r = 0;
      let g = 0;
      let b = 0;
      let cnt = 0;

      // Prefer 4-connected fluid neighbors
      if (col > 0 && obstacleU8[idx - 1] === 0) {
        const o = (idx - 1) * 4;
        r += rgba[o];
        g += rgba[o + 1];
        b += rgba[o + 2];
        cnt++;
      }
      if (col + 1 < width && obstacleU8[idx + 1] === 0) {
        const o = (idx + 1) * 4;
        r += rgba[o];
        g += rgba[o + 1];
        b += rgba[o + 2];
        cnt++;
      }
      if (row > 0 && obstacleU8[idx - width] === 0) {
        const o = (idx - width) * 4;
        r += rgba[o];
        g += rgba[o + 1];
        b += rgba[o + 2];
        cnt++;
      }
      if (row + 1 < height && obstacleU8[idx + width] === 0) {
        const o = (idx + width) * 4;
        r += rgba[o];
        g += rgba[o + 1];
        b += rgba[o + 2];
        cnt++;
      }

      // Diagonal fallback for crisp outer corners
      if (cnt === 0) {
        const drs = [-1, 1];
        const dcs = [-1, 1];
        for (let a = 0; a < 2; a++) {
          const nr = row + drs[a];
          if (nr < 0 || nr >= height) continue;
          const nRowOff = nr * width;
          for (let bIdx = 0; bIdx < 2; bIdx++) {
            const nc = col + dcs[bIdx];
            if (nc < 0 || nc >= width) continue;
            const nIdx = nRowOff + nc;
            if (obstacleU8[nIdx] === 0) {
              const o = nIdx * 4;
              r += rgba[o];
              g += rgba[o + 1];
              b += rgba[o + 2];
              cnt++;
            }
          }
        }
      }

      const dst = idx * 4;
      if (cnt > 0) {
        rgba[dst] = (r / cnt) | 0;
        rgba[dst + 1] = (g / cnt) | 0;
        rgba[dst + 2] = (b / cnt) | 0;
      }
      if (zeroAlphaInSolid) {
        rgba[dst + 3] = 0;
      }
    }
  }
}
