import type { components } from "./api-types";

type Metric = components["schemas"]["MetricValue"];

export const NONE = "–";

export function percent(x: number | null | undefined, digits = 0): string {
  return x === null || x === undefined ? NONE : `${(100 * x).toFixed(digits)}%`;
}

/** A difference of two rates, in percentage points. */
export function points(x: number | null | undefined, digits = 0): string {
  if (x === null || x === undefined) return NONE;
  const text = Math.abs(100 * x).toFixed(digits);
  if (Number(text) === 0) return "0 pts";
  return `${x > 0 ? "+" : "−"}${text} pts`;
}

export function usd(x: number | null | undefined): string {
  if (x === null || x === undefined) return NONE;
  if (x === 0) return "$0";
  if (x < 0.00005) return "<$0.0001";
  return x < 1 ? `$${x.toFixed(4)}` : `$${x.toFixed(2)}`;
}

export function count(x: number): string {
  return x.toLocaleString("en-US");
}

export function compact(x: number): string {
  return x < 10_000 ? count(x) : new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(x);
}

export function duration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return NONE;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)} s`;
  const minutes = Math.floor(s / 60);
  return minutes < 60 ? `${minutes} min ${Math.floor(s % 60)} s` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

const TIME = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
});

export function when(iso: string | null | undefined): string {
  return iso === null || iso === undefined ? NONE : TIME.format(new Date(iso));
}

/** `sha256:fc4c99d0…` to `fc4c99d0`. */
export function shortHash(hash: string): string {
  return hash.replace(/^sha256:/, "").slice(0, 8);
}

/** The end of a UUIDv7: its start is a timestamp that neighbours share. */
export function shortId(id: string): string {
  return id.slice(-8);
}

export function words(id: string): string {
  return id.replaceAll("_", " ");
}

/** A metric's value, or why it has none. Never a zero in place of "unknown". */
export function metric(m: Metric | null | undefined, show: (x: number) => string): { text: string; note: string | null } {
  if (m === null || m === undefined) return { text: NONE, note: null };
  return m.value === null ? { text: NONE, note: m.reason ?? "undefined" } : { text: show(m.value), note: null };
}

export function json(value: unknown): string {
  return typeof value === "string" ? value : (JSON.stringify(value, null, 2) ?? "");
}
