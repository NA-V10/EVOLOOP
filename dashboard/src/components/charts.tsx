"use client";
import { type KeyboardEvent, type PointerEvent, type ReactNode, useEffect, useId, useRef, useState } from "react";
import { ticks } from "@/lib/graph";

/** Width of the container, so the SVG draws at true pixels and text never scales. */
export function useWidth(): [(node: HTMLDivElement | null) => void, number] {
  const [node, setNode] = useState<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    if (node === null) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry?.contentRect.width ?? 0)));
    observer.observe(node);
    return () => observer.disconnect();
  }, [node]);
  return [setNode, width];
}

function Tip({ x, width, children }: { x: number; width: number; children: ReactNode }) {
  const right = x > width / 2;
  return (
    <div
      className="tip pointer-events-none absolute top-0 left-0 z-10 w-max rounded-lg border border-rule-strong bg-surface px-3 py-2 text-[13px] shadow-[var(--lift)]"
      style={{
        maxWidth: Math.min(260, (right ? x : width - x) - 12),
        transform: right ? `translateX(calc(${x - 12}px - 100%))` : `translateX(calc(${x + 12}px - 0%))`,
      }}
    >
      {children}
    </div>
  );
}

/** The chart, and the same numbers as a table. */
export function WithTable({ chart, table }: { chart: ReactNode; table: ReactNode }) {
  return (
    <>
      {chart}
      <details className="mt-2 text-[13px]">
        <summary className="w-fit text-ink-2 underline underline-offset-3 transition-colors hover:text-accent">Show as table</summary>
        <div className="mt-2 overflow-x-auto">{table}</div>
      </details>
    </>
  );
}

export type Series = { id: string; name: string; color: string; points: { x: number; y: number }[] };

/** Lines over a shared numeric x. Crosshair and arrow keys read every series at the nearest x; a legend entry singles one out. */
export function Lines({
  series,
  xLabel,
  yLabel,
  showX,
  showY,
  max,
  height = 220,
}: {
  series: readonly Series[];
  xLabel: string;
  yLabel: string;
  showX: (x: number) => string;
  showY: (y: number) => string;
  max?: number;
  height?: number;
}) {
  const [box, width] = useWidth();
  const [at, setAt] = useState<number | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [held, setHeld] = useState<string | null>(null);
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const yTicks = ticks(max ?? Math.max(0, ...series.flatMap((s) => s.points.map((p) => p.y))));
  const top = yTicks.at(-1) ?? 1;
  const [left, right, up, down] = [58, 18, 24, 40];
  const [lo, hi] = [xs[0] ?? 0, xs.at(-1) ?? 1];
  const px = (x: number) => (hi === lo ? left : left + ((x - lo) / (hi - lo)) * (width - left - right));
  const py = (y: number) => up + (1 - y / top) * (height - up - down);
  const every = Math.max(1, Math.ceil(xs.length / Math.max(1, Math.floor((width - left) / 64))));
  const move = (e: PointerEvent<SVGSVGElement>) => {
    const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
    let best = 0;
    xs.forEach((v, i) => {
      if (Math.abs(px(v) - x) < Math.abs(px(xs[best] ?? 0) - x)) best = i;
    });
    setAt(best);
  };
  const key = (e: KeyboardEvent) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step === undefined) return;
    e.preventDefault();
    setAt((old) => Math.min(xs.length - 1, Math.max(0, old === null ? 0 : old + step)));
  };
  const x = at === null ? undefined : xs[at];
  const names = [...new Map(series.map((s) => [s.name, s.color]))];
  const single = names.find(([name]) => name === (hover ?? held))?.[0];
  const only = series.length === 1 ? series[0] : undefined;
  const line = (s: Series) => s.points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ");
  return (
    <div>
      {names.length > 1 && (
        <ul className="mb-2 flex flex-wrap gap-x-5 gap-y-1 text-[13px]">
          {names.map(([name, color]) => (
            <li key={name}>
              <button
                type="button"
                aria-pressed={held === name}
                onClick={() => setHeld(held === name ? null : name)}
                onPointerEnter={() => setHover(name)}
                onPointerLeave={() => setHover(null)}
                className="-mx-1.5 rounded-md px-1.5 py-0.5 transition-colors hover:bg-sunk aria-pressed:bg-accent-soft"
              >
                <span className="mr-1.5 inline-block h-[3px] w-4 rounded-full align-middle" style={{ background: color }} />
                {name}
              </button>
            </li>
          ))}
        </ul>
      )}
      <div ref={box} className="relative">
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={`${yLabel} by ${xLabel}. Use the arrow keys to read values.`}
            tabIndex={0}
            onPointerMove={move}
            onPointerLeave={() => setAt(null)}
            onKeyDown={key}
            onBlur={() => setAt(null)}
          >
            <text x={0} y={11} fontSize={12} fill="var(--ink-2)">
              {yLabel}
            </text>
            {yTicks.map((t) => (
              <g key={t}>
                <line x1={left} x2={width - right} y1={py(t)} y2={py(t)} stroke={t === 0 ? "var(--rule-strong)" : "var(--rule)"} />
                <text x={left - 8} y={py(t) + 4} textAnchor="end" fontSize={12} fill="var(--ink-2)" className="tabular-nums">
                  {showY(t)}
                </text>
              </g>
            ))}
            {xs.map((v, i) =>
              i % every === 0 ? (
                <text key={v} x={px(v)} y={height - 22} textAnchor="middle" fontSize={12} fill="var(--ink-2)">
                  {showX(v)}
                </text>
              ) : null,
            )}
            <text x={width - right} y={height - 4} textAnchor="end" fontSize={12} fill="var(--ink-2)">
              {xLabel}
            </text>
            {only !== undefined && only.points.length > 1 && (
              <polygon
                points={`${px(only.points[0]?.x ?? 0)},${py(0)} ${line(only)} ${px(only.points.at(-1)?.x ?? 0)},${py(0)}`}
                fill={only.color}
                fillOpacity={0.1}
                className="wipe"
              />
            )}
            {x !== undefined && <line x1={0} x2={0} y1={up} y2={height - down} stroke="var(--ink-2)" className="cursor" style={{ transform: `translateX(${px(x)}px)` }} />}
            {series.map((s) => (
              <g key={s.id} className="edge" opacity={single === undefined || single === s.name ? 1 : 0.18}>
                <polyline
                  points={line(s)}
                  pathLength={1}
                  className="draw"
                  fill="none"
                  stroke={s.color}
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
                {s.points.map((p, i) => (
                  <circle
                    key={p.x}
                    cx={px(p.x)}
                    cy={py(p.y)}
                    r={4.5}
                    fill={s.color}
                    stroke="var(--surface)"
                    strokeWidth={2}
                    className="pop"
                    style={{ animationDelay: `${(500 * i) / s.points.length}ms`, scale: x === p.x ? "1.4" : "1", transition: "scale 180ms var(--out)" }}
                  />
                ))}
              </g>
            ))}
          </svg>
        )}
        {x !== undefined && (
          <Tip x={px(x)} width={width}>
            <p className="text-ink-2">
              {xLabel} {showX(x)}
            </p>
            {series.map((s) => {
              const p = s.points.find((q) => q.x === x);
              return p === undefined ? null : (
                <p key={s.id}>
                  <span className="mr-1.5 inline-block h-[2px] w-3 align-middle" style={{ background: s.color }} />
                  <strong className="font-semibold">{showY(p.y)}</strong> <span className="text-ink-2">{s.id}</span>
                </p>
              );
            })}
          </Tip>
        )}
      </div>
    </div>
  );
}

export type Range = { id: string; label: string; low: number; estimate: number; high: number; note?: string };

/** Estimates with their intervals against zero (or against nothing, when `zero` is false). */
export function Intervals({ rows, show, zero = true }: { rows: readonly Range[]; show: (x: number) => string; zero?: boolean }) {
  const [box, width] = useWidth();
  const [at, setAt] = useState<number | null>(null);
  const labels = 92;
  const line = 34;
  const lo = Math.min(0, ...rows.map((r) => r.low));
  const hi = Math.max(zero ? 0 : 1, ...rows.map((r) => r.high));
  const pad = (hi - lo) * 0.04 || 0.05;
  const px = (v: number) => labels + ((v - lo + pad) / (hi - lo + 2 * pad)) * (width - labels - 8);
  const active = at === null ? undefined : rows[at];
  const marks = zero ? [lo, 0, hi] : [0, 0.5, 1];
  const shown = marks.filter((m, i) => marks.indexOf(m) === i && marks.every((o, j) => j <= i || Math.abs(px(o) - px(m)) > 56 || m === 0));
  return (
    <div ref={box} className="relative">
      {width > 0 && (
        <svg width={width} height={rows.length * line + 26} role="group" aria-label="Estimates with confidence intervals">
          {shown.map((m) => (
            <g key={m}>
              <line x1={px(m)} x2={px(m)} y1={0} y2={rows.length * line} stroke={m === 0 ? "var(--rule-strong)" : "var(--rule)"} />
              <text x={px(m)} y={rows.length * line + 18} textAnchor="middle" fontSize={12} fill="var(--ink-2)">
                {show(m)}
              </text>
            </g>
          ))}
          {rows.map((r, i) => (
            <g
              key={r.id}
              tabIndex={0}
              role="img"
              aria-label={`${r.label}: ${show(r.estimate)}, interval ${show(r.low)} to ${show(r.high)}`}
              onPointerEnter={() => setAt(i)}
              onPointerLeave={() => setAt(null)}
              onFocus={() => setAt(i)}
              onBlur={() => setAt(null)}
            >
              <rect x={0} y={i * line} width={width} height={line} rx={6} fill={at === i ? "var(--sunk)" : "transparent"} style={{ transition: "fill 150ms" }} />
              <text x={4} y={i * line + 21} fontSize={13} fill="var(--ink)">
                {r.label}
              </text>
              <line x1={px(r.low)} x2={px(r.high)} y1={i * line + 17} y2={i * line + 17} stroke="var(--s1)" strokeWidth={2} strokeLinecap="round" pathLength={1} className="draw" />
              <circle
                cx={px(r.estimate)}
                cy={i * line + 17}
                r={5}
                fill="var(--s1)"
                stroke="var(--surface)"
                strokeWidth={2}
                className="pop"
                style={{ animationDelay: `${200 + 60 * i}ms` }}
              />
            </g>
          ))}
        </svg>
      )}
      {active !== undefined && (
        <Tip x={px(active.estimate)} width={width}>
          <strong className="font-semibold">{show(active.estimate)}</strong>{" "}
          <span className="text-ink-2">
            {active.label}, {show(active.low)} to {show(active.high)}
          </span>
          {active.note !== undefined && <p className="text-ink-2">{active.note}</p>}
        </Tip>
      )}
    </div>
  );
}

export type Bar = { id: string; label: string; value: number; note?: string };

/** Ranked horizontal bars in one hue; the value stands at the bar's end. */
export function Bars({ rows, show }: { rows: readonly Bar[]; show: (x: number) => string }) {
  const max = Math.max(...rows.map((r) => r.value), 0);
  return (
    <ul className="-mx-2">
      {rows.map((r, i) => (
        <li key={r.id} title={r.note} className="grid grid-cols-[minmax(0,11rem)_minmax(0,1fr)] items-center gap-3 rounded-lg px-2 py-1 transition-colors hover:bg-sunk">
          <span className="truncate" title={r.label}>
            {r.label}
          </span>
          <span className="flex items-center gap-2 border-l border-rule-strong">
            <span
              className="grow-right h-4 min-w-[2px] rounded-r-[4px] bg-[var(--s1)] transition-[width] duration-500"
              style={{ animationDelay: `${120 + 50 * i}ms`, width: `calc(${max > 0 ? (100 * r.value) / max : 0}% - 5rem * ${max > 0 ? r.value / max : 0})` }}
            />
            <span className="tabular-nums">{show(r.value)}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

const STEPS = ["--seq-0", "--seq-1", "--seq-2", "--seq-3", "--seq-4", "--seq-5", "--seq-6"];

/** How likely each arm was to be chosen in each generation; the chosen one is ringed. */
export function Heat({
  rows,
  columns,
}: {
  rows: readonly string[];
  columns: readonly { id: string; title: string; chosen: string; values: Readonly<Record<string, number>> }[];
}) {
  const [at, setAt] = useState<{ row: string; column: number } | null>(null);
  const hint = useId();
  const grid = useRef<HTMLTableElement>(null);
  const cell = at === null ? undefined : columns[at.column];
  return (
    <div>
      <div className="overflow-x-auto pb-1">
        <table ref={grid} className="border-separate border-spacing-[2px]" aria-describedby={hint}>
          <thead>
            <tr>
              <td />
              {columns.map((c) => (
                <th key={c.id} scope="col" className="min-w-8 text-center text-[12px] font-normal">
                  {c.title}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row}>
                <th scope="row" className="pr-3 text-[13px] font-normal text-ink">
                  {row.replaceAll("_", " ")}
                </th>
                {columns.map((c, i) => {
                  const p = c.values[row];
                  const step = p === undefined ? undefined : STEPS[Math.min(6, Math.floor(p * 7))];
                  const text = p === undefined ? "not available" : `${Math.round(100 * p)}%`;
                  return (
                    <td key={c.id} className="p-0">
                      <button
                        type="button"
                        aria-label={`${row.replaceAll("_", " ")}, generation ${c.title}: ${text}${c.chosen === row ? ", chosen" : ""}`}
                        onPointerEnter={() => setAt({ row, column: i })}
                        onPointerLeave={() => setAt(null)}
                        onFocus={() => setAt({ row, column: i })}
                        onBlur={() => setAt(null)}
                        className="pop block h-7 w-full min-w-8 rounded-[4px] transition-[scale] duration-200 hover:scale-115"
                        style={{
                          animationDelay: `${40 * i}ms`,
                          background: step === undefined ? "transparent" : `var(${step})`,
                          boxShadow: c.chosen === row ? "inset 0 0 0 2px var(--surface), 0 0 0 2px var(--ink)" : undefined,
                        }}
                      />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div id={hint} className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-[13px] text-ink-2">
        <span className="flex items-center gap-1.5">
          0%
          {STEPS.map((s) => (
            <span key={s} className="-mx-[3px] inline-block h-3 w-4" style={{ background: `var(${s})` }} />
          ))}
          100% chance of being chosen
        </span>
        <span>
          <span className="mr-2 ml-1 inline-block h-3 w-3 rounded-[2px] align-[-1px] ring-2 ring-ink" />
          chosen
        </span>
      </div>
      <p aria-live="polite" className="mt-1 min-h-5 text-[13px]">
        {at !== null && cell !== undefined && (
          <>
            <strong className="font-semibold">{Math.round(100 * (cell.values[at.row] ?? 0))}%</strong>{" "}
            {at.row.replaceAll("_", " ")}, generation {cell.title}
          </>
        )}
      </p>
    </div>
  );
}
