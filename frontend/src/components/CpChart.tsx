interface CpChartProps {
  cpUpper: Array<[number, number]>;
  cpLower: Array<[number, number]>;
  cl: number;
  cmC4: number;
  cpMin: number;
}

/**
 * Compact scientific Cp(x/c) distribution plot with standard aerospace inverted
 * Y-axis (negative suction pressure at the top, Cp = +1 stagnation at bottom).
 */
export function CpChart({ cpUpper, cpLower, cl, cmC4, cpMin }: CpChartProps) {
  const width = 264;
  const height = 132;
  const padL = 30;
  const padR = 8;
  const padT = 10;
  const padB = 20;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const yMin = Math.min(-1.5, Math.floor(Math.max(-4.5, cpMin) * 2) / 2 - 0.25);
  const yMax = 1.15;

  const toX = (xc: number) => padL + Math.max(0, Math.min(1, xc)) * plotW;
  // Inverted Y-axis: lower (more negative) Cp sits higher on the plot
  const toY = (cp: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, cp));
    return padT + ((clamped - yMin) / (yMax - yMin)) * plotH;
  };

  const buildPath = (pts: Array<[number, number]>) => {
    if (pts.length === 0) return "";
    return pts
      .map(([x, y], idx) => `${idx === 0 ? "M" : "L"}${toX(x).toFixed(1)},${toY(y).toFixed(1)}`)
      .join(" ");
  };

  const upperPath = buildPath(cpUpper);
  const lowerPath = buildPath(cpLower);
  const yZero = toY(0);
  const yTicks = [yMin, 0, 1.0];
  const xTicks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <div className="flex flex-col gap-1.5">
      {/* Key aerodynamic coefficients */}
      <div
        className="font-mono-tabular grid grid-cols-3 gap-1 rounded-[3px] border px-2 py-1.5 text-center text-[11px]"
        style={{
          backgroundColor: "var(--bg-control)",
          borderColor: "var(--border)",
        }}
      >
        <div>
          <div className="text-[9px]" style={{ color: "var(--text-muted)" }}>
            Cl (подъём.)
          </div>
          <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
            {cl >= 0 ? `+${cl.toFixed(3)}` : cl.toFixed(3)}
          </div>
        </div>
        <div
          className="border-x px-1"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div className="text-[9px]" style={{ color: "var(--text-muted)" }}>
            Cm (c/4)
          </div>
          <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
            {cmC4 >= 0 ? `+${cmC4.toFixed(3)}` : cmC4.toFixed(3)}
          </div>
        </div>
        <div>
          <div className="text-[9px]" style={{ color: "var(--text-muted)" }}>
            Cp min
          </div>
          <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
            {cpMin.toFixed(2)}
          </div>
        </div>
      </div>

      {/* Inverted-Y Cp(x/c) SVG plot */}
      <div
        className="rounded-[3px] border p-1"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border)",
        }}
      >
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="block h-auto w-full"
          role="img"
          aria-label="Распределение коэффициента давления Cp по хорде"
        >
          {/* Vertical gridlines */}
          {xTicks.map((xt) => {
            const x = toX(xt);
            return (
              <g key={xt}>
                <line
                  x1={x}
                  y1={padT}
                  x2={x}
                  y2={padT + plotH}
                  stroke="var(--border-subtle)"
                  strokeWidth="0.75"
                />
                <text
                  x={x}
                  y={height - 5}
                  textAnchor="middle"
                  fontSize="8.5"
                  fill="var(--text-muted)"
                  fontFamily="monospace"
                >
                  {xt.toFixed(xt === 0 || xt === 1 ? 0 : 2)}
                </text>
              </g>
            );
          })}

          {/* Horizontal ticks & Cp = 0 reference line */}
          {yTicks.map((yt) => {
            const y = toY(yt);
            const isZero = Math.abs(yt) < 1e-6;
            return (
              <g key={yt}>
                <line
                  x1={padL}
                  y1={y}
                  x2={padL + plotW}
                  y2={y}
                  stroke={isZero ? "var(--border-strong)" : "var(--border-subtle)"}
                  strokeWidth={isZero ? "1" : "0.75"}
                  strokeDasharray={isZero ? "3 2" : undefined}
                />
                <text
                  x={padL - 4}
                  y={y + 3}
                  textAnchor="end"
                  fontSize="8.5"
                  fill="var(--text-muted)"
                  fontFamily="monospace"
                >
                  {yt.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Plot frame */}
          <rect
            x={padL}
            y={padT}
            width={plotW}
            height={plotH}
            fill="none"
            stroke="var(--border)"
            strokeWidth="0.9"
          />

          {/* Zero axis subtle label */}
          <text
            x={padL + plotW - 2}
            y={yZero - 3}
            textAnchor="end"
            fontSize="7.5"
            fill="var(--text-muted)"
            fontFamily="monospace"
          >
            Cp=0
          </text>

          {/* Lower surface curve */}
          {lowerPath && (
            <path
              d={lowerPath}
              fill="none"
              stroke="#c0402e"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
          )}

          {/* Upper surface curve (suction side) */}
          {upperPath && (
            <path
              d={upperPath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="1.75"
              strokeLinejoin="round"
            />
          )}
        </svg>

        {/* Legend */}
        <div
          className="mt-0.5 flex items-center justify-between px-1 text-[10px]"
          style={{ color: "var(--text-muted)" }}
        >
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-1">
              <span
                className="inline-block h-0.5 w-3"
                style={{ backgroundColor: "var(--accent)" }}
              />
              Верхняя
            </span>
            <span className="flex items-center gap-1">
              <span
                className="inline-block h-0.5 w-3"
                style={{ backgroundColor: "#c0402e" }}
              />
              Нижняя
            </span>
          </div>
          <span className="font-mono-tabular">x/c (ось −Cp↑)</span>
        </div>
      </div>
    </div>
  );
}
