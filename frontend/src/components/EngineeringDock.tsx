import { RotateCcw } from "lucide-react";
import type { HistoryPoint, TelemetryMessage } from "../api/types";

interface EngineeringDockProps {
  history: HistoryPoint[];
  telemetry: TelemetryMessage | null;
  dimension?: number;
  forceUnits?: string;
  onClearHistory: () => void;
}

function formatSci(val: number | undefined): string {
  if (val === undefined || !Number.isFinite(val) || val <= 0) return "—";
  return val.toExponential(1);
}

function formatSigned(val: number | undefined, digits = 3): string {
  if (val === undefined || !Number.isFinite(val)) return "—";
  return val >= 0 ? `+${val.toFixed(digits)}` : val.toFixed(digits);
}

export function EngineeringDock({
  history,
  telemetry,
  dimension = 2,
  forceUnits,
  onClearHistory,
}: EngineeringDockProps) {
  const is3D = dimension === 3;
  const fUnits = forceUnits ?? (is3D ? "Н" : "Н/м");
  const m = telemetry?.metrics;
  const cdAvg = m?.cd_avg ?? m?.cd;
  const clAvg = m?.cl_avg ?? m?.cl;
  const csAvg = m?.cs_avg ?? m?.cs;
  const ldAvg = m?.l_over_d_avg ?? m?.l_over_d;
  const fxSi = m?.fx_si;
  const fySi = m?.fy_si;
  const fzSi = m?.fz_si;
  const strouhal = m?.strouhal;
  const residual = m?.residual;

  // Chart geometry matched to wide card aspect ratio (~560x88 px at 1440p)
  const W = 680;
  const H = 96;
  const pL = 42;
  const pR = 10;
  const pT = 8;
  const pB = 16;
  const plotW = W - pL - pR;
  const plotH = H - pT - pB;

  const pts = history.slice(-180);
  const n = pts.length;
  const toX = (idx: number) =>
    n <= 1 ? pL + plotW * 0.5 : pL + (idx / (n - 1)) * plotW;

  // 1. Force history chart bounds (Cd & Cl)
  let fMin = -0.5;
  let fMax = 1.5;
  if (n > 0) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const pt of pts) {
      if (pt.cd < lo) lo = pt.cd;
      if (pt.cl < lo) lo = pt.cl;
      if (pt.cd > hi) hi = pt.cd;
      if (pt.cl > hi) hi = pt.cl;
    }
    const pad = Math.max(0.15, (hi - lo) * 0.15);
    fMin = Math.min(-0.2, lo - pad);
    fMax = Math.max(0.5, hi + pad);
  }
  const toForceY = (v: number) =>
    pT + (1 - (Math.max(fMin, Math.min(fMax, v)) - fMin) / Math.max(fMax - fMin, 1e-6)) * plotH;

  const cdPath = pts
    .map((pt, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toForceY(pt.cd).toFixed(1)}`)
    .join(" ");
  const clPath = pts
    .map((pt, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toForceY(pt.cl).toFixed(1)}`)
    .join(" ");
  const yZero = toForceY(0);

  // 2. Log10 Residual convergence chart bounds (10^-5 .. 10^-1)
  const logMin = -5.5;
  const logMax = -0.5;
  const toResY = (res: number) => {
    const lv = Math.log10(Math.max(1e-6, res));
    const clamped = Math.max(logMin, Math.min(logMax, lv));
    return pT + (1 - (clamped - logMin) / (logMax - logMin)) * plotH;
  };
  const resPath = pts
    .filter((pt) => pt.residual > 0)
    .map(
      (pt, i, arr) =>
        `${i === 0 ? "M" : "L"}${(arr.length <= 1 ? pL + plotW * 0.5 : pL + (i / (arr.length - 1)) * plotW).toFixed(1)},${toResY(pt.residual).toFixed(1)}`,
    )
    .join(" ");

  return (
    <section
      className="shrink-0 border-t px-4 py-2.5 select-none"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderColor: "var(--border)",
      }}
    >
      {/* KPI Readout Row */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="font-mono-tabular flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px]">
          <span>
            <span style={{ color: "var(--text-muted)" }}>Cd: </span>
            <strong style={{ color: "#c0402e" }}>
              {cdAvg !== undefined ? cdAvg.toFixed(3) : "—"}
            </strong>
          </span>
          <span>
            <span style={{ color: "var(--text-muted)" }}>Cl: </span>
            <strong style={{ color: "var(--accent)" }}>
              {formatSigned(clAvg, 3)}
            </strong>
          </span>
          {is3D && (
            <span>
              <span style={{ color: "var(--text-muted)" }}>Cs: </span>
              <strong style={{ color: "#1f7a4c" }}>
                {formatSigned(csAvg, 3)}
              </strong>
            </span>
          )}
          <span>
            <span style={{ color: "var(--text-muted)" }}>L/D: </span>
            <strong style={{ color: "var(--text-primary)" }}>
              {ldAvg !== undefined ? ldAvg.toFixed(2) : "—"}
            </strong>
          </span>
          <span style={{ color: "var(--border-strong)" }}>|</span>
          <span>
            <span style={{ color: "var(--text-muted)" }}>Fx: </span>
            <strong style={{ color: "var(--text-primary)" }}>
              {fxSi !== undefined ? `${fxSi.toFixed(2)} ${fUnits}` : "—"}
            </strong>
          </span>
          <span>
            <span style={{ color: "var(--text-muted)" }}>Fy: </span>
            <strong style={{ color: "var(--text-primary)" }}>
              {fySi !== undefined ? `${formatSigned(fySi, 2)} ${fUnits}` : "—"}
            </strong>
          </span>
          {is3D && (
            <span>
              <span style={{ color: "var(--text-muted)" }}>Fz: </span>
              <strong style={{ color: "var(--text-primary)" }}>
                {fzSi !== undefined ? `${formatSigned(fzSi, 2)} ${fUnits}` : "—"}
              </strong>
            </span>
          )}
          {strouhal !== undefined && strouhal !== null && (
            <>
              <span style={{ color: "var(--border-strong)" }}>|</span>
              <span>
                <span style={{ color: "var(--text-muted)" }}>St: </span>
                <strong style={{ color: "var(--text-primary)" }}>
                  {strouhal.toFixed(3)}
                </strong>
              </span>
            </>
          )}
          <span style={{ color: "var(--border-strong)" }}>|</span>
          <span>
            <span style={{ color: "var(--text-muted)" }}>Res: </span>
            <strong style={{ color: "var(--text-primary)" }}>
              {formatSci(residual)}
            </strong>
          </span>
        </div>

        <button
          type="button"
          onClick={onClearHistory}
          title="Очистить историю графиков"
          className="flex h-6 items-center gap-1 rounded-[3px] border px-2 text-[10.5px] transition-colors"
          style={{
            backgroundColor: "var(--bg-control)",
            borderColor: "var(--border)",
            color: "var(--text-secondary)",
          }}
        >
          <RotateCcw className="h-3 w-3" />
          Очистить графики
        </button>
      </div>

      {/* Dual Engineering Charts */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {/* Left: Cd(t) & Cl(t) */}
        <div
          className="rounded-[2px] border px-2 py-1.5"
          style={{
            backgroundColor: "var(--bg-panel)",
            borderColor: "var(--border)",
          }}
        >
          <div className="mb-1 flex items-center justify-between text-[10.5px]">
            <span className="font-semibold" style={{ color: "var(--text-secondary)" }}>
              Аэродинамические коэффициенты Cd(t), Cl(t)
            </span>
            <div className="flex items-center gap-2.5 text-[10px]" style={{ color: "var(--text-muted)" }}>
              <span className="flex items-center gap-1">
                <span className="inline-block h-0.5 w-2.5" style={{ backgroundColor: "#c0402e" }} />
                Cd
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-0.5 w-2.5" style={{ backgroundColor: "var(--accent)" }} />
                Cl
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="block h-[88px] w-full">
            {[fMax, (fMax + fMin) * 0.5, fMin].map((tick, idx) => {
              const y = toForceY(tick);
              return (
                <g key={idx}>
                  <line
                    x1={pL}
                    y1={y}
                    x2={pL + plotW}
                    y2={y}
                    stroke="var(--border-subtle)"
                    strokeWidth="0.75"
                  />
                  <text
                    x={pL - 4}
                    y={y + 3}
                    textAnchor="end"
                    fontSize="8.5"
                    fill="var(--text-muted)"
                    fontFamily="monospace"
                  >
                    {tick.toFixed(2)}
                  </text>
                </g>
              );
            })}

            {fMin < 0 && fMax > 0 && (
              <line
                x1={pL}
                y1={yZero}
                x2={pL + plotW}
                y2={yZero}
                stroke="var(--border-strong)"
                strokeWidth="0.9"
                strokeDasharray="3 2"
              />
            )}

            <rect
              x={pL}
              y={pT}
              width={plotW}
              height={plotH}
              fill="none"
              stroke="var(--border)"
              strokeWidth="0.85"
            />

            {cdPath && (
              <path
                d={cdPath}
                fill="none"
                stroke="#c0402e"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
            )}
            {clPath && (
              <path
                d={clPath}
                fill="none"
                stroke="var(--accent)"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
            )}

            {n > 0 && (
              <>
                <text
                  x={pL}
                  y={H - 4}
                  fontSize="8"
                  fill="var(--text-muted)"
                  fontFamily="monospace"
                >
                  #{pts[0].step}
                </text>
                <text
                  x={pL + plotW}
                  y={H - 4}
                  textAnchor="end"
                  fontSize="8"
                  fill="var(--text-muted)"
                  fontFamily="monospace"
                >
                  #{pts[n - 1].step} ({pts[n - 1].t_s.toFixed(3)} с)
                </text>
              </>
            )}
          </svg>
        </div>

        {/* Right: Log10 Residual Convergence */}
        <div
          className="rounded-[2px] border px-2 py-1.5"
          style={{
            backgroundColor: "var(--bg-panel)",
            borderColor: "var(--border)",
          }}
        >
          <div className="mb-1 flex items-center justify-between text-[10.5px]">
            <span className="font-semibold" style={{ color: "var(--text-secondary)" }}>
              Сходимость по скорости (log₁₀ Residual)
            </span>
            <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
              {n} точек
            </span>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="block h-[88px] w-full">
            {[-1, -2, -3, -4, -5].map((exp) => {
              const y = toResY(10 ** exp);
              return (
                <g key={exp}>
                  <line
                    x1={pL}
                    y1={y}
                    x2={pL + plotW}
                    y2={y}
                    stroke="var(--border-subtle)"
                    strokeWidth="0.75"
                  />
                  <text
                    x={pL - 4}
                    y={y + 3}
                    textAnchor="end"
                    fontSize="8.5"
                    fill="var(--text-muted)"
                    fontFamily="monospace"
                  >
                    1e{exp}
                  </text>
                </g>
              );
            })}

            <rect
              x={pL}
              y={pT}
              width={plotW}
              height={plotH}
              fill="none"
              stroke="var(--border)"
              strokeWidth="0.85"
            />

            {resPath && (
              <path
                d={resPath}
                fill="none"
                stroke="#1f7a4c"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
            )}

            {n > 0 && (
              <text
                x={pL + plotW}
                y={H - 4}
                textAnchor="end"
                fontSize="8"
                fill="var(--text-muted)"
                fontFamily="monospace"
              >
                L2 Δ|u|/|u| per step
              </text>
            )}
          </svg>
        </div>
      </div>
    </section>
  );
}
