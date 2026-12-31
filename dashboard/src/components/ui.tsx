"use client";
import { lineDiff } from "@/lib/diff";
import Link from "next/link";
import type { ReactNode } from "react";
import type { Loaded, Metric } from "@/lib/api";
import { metric, shortHash, words } from "@/lib/format";

/** A section of the bench. */
export function Panel({
  title,
  note,
  actions,
  children,
  className = "",
}: {
  title: string;
  note?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section aria-label={title} className={`panel min-w-0 px-5 pt-4 pb-5 ${className}`}>
      <div className="mb-4 flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
        <div className="min-w-0">
          <h2>{title}</h2>
          {note !== undefined && <p className="max-w-[72ch] text-[13px] text-ink-2">{note}</p>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  );
}

/** Text that rises into its line. Give it a key to play again when the text changes. */
export function Rise({ children }: { children: ReactNode }) {
  return (
    <span className="rise">
      <span>{children}</span>
    </span>
  );
}

export function PageHead({ title, children, controls }: { title: string; children: ReactNode; controls?: ReactNode }) {
  return (
    <header className="mb-7 flex flex-wrap items-end justify-between gap-x-8 gap-y-3">
      <div className="min-w-0">
        <h1 className="[overflow-wrap:anywhere]">
          <Rise key={title}>{title}</Rise>
        </h1>
        <p className="mt-1.5 max-w-[80ch] text-ink-2">{children}</p>
      </div>
      {controls !== undefined && <div className="flex flex-wrap items-end gap-3">{controls}</div>}
    </header>
  );
}

/** What is missing, and how it comes to exist. Never a placeholder number. */
export function Empty({ title, children, command }: { title: string; children?: ReactNode; command?: string }) {
  return (
    <div className="rounded-lg border border-dashed border-rule-strong px-4 py-3">
      <p className="font-medium">{title}</p>
      {children !== undefined && <div className="max-w-[64ch] text-ink-2">{children}</div>}
      {command !== undefined && <pre className="code mt-2 bg-sunk px-3 py-2">{command}</pre>}
    </div>
  );
}

/** Shows an error, the first load, or the content (dimmed while newer content loads). */
export function Load<T>({ of, children }: { of: Loaded<T>; children: (data: T) => ReactNode }) {
  if (of.error !== null && of.data === null)
    return (
      <div role="alert" className="border-l-2 border-[var(--critical)] py-1 pl-4">
        <p className="font-medium">Could not load this.</p>
        <p className="text-ink-2">{of.error.message}</p>
        <button type="button" className="btn mt-2" onClick={of.reload}>
          Try again
        </button>
      </div>
    );
  if (of.data === null) return (
      <div className="py-2">
        <p className="mb-2 text-ink-2">Loading…</p>
        <div aria-hidden className="scan" />
      </div>
    );
  return (
    <div className="min-w-0">
      {of.error !== null && (
        <p role="alert" className="mb-2 text-[13px]">
          <Mark kind="warning" /> Showing the last answer. {of.error.message}
        </p>
      )}
      {children(of.data)}
    </div>
  );
}

type Kind = "good" | "warning" | "critical" | "running" | "off";
const COLOR: Record<Kind, string> = {
  good: "var(--good)",
  warning: "var(--warning)",
  critical: "var(--critical)",
  running: "var(--s1)",
  off: "var(--neutral)",
};

/** A status glyph: shape and colour together, always next to a word. */
export function Mark({ kind }: { kind: Kind }) {
  return (
    <svg
      aria-hidden
      width="11"
      height="11"
      viewBox="0 0 12 12"
      className={`mr-1.5 inline-block align-[-1px] ${kind === "running" ? "pulse" : ""}`}
    >
      {kind === "good" && <path d="M1.5 6.5 4.8 10 10.8 2.5" fill="none" stroke={COLOR.good} strokeWidth="2.4" />}
      {kind === "critical" && <path d="M2 2l8 8M10 2l-8 8" stroke={COLOR.critical} strokeWidth="2.4" />}
      {kind === "warning" && <path d="M6 1 11.6 11H.4z" fill={COLOR.warning} />}
      {kind === "running" && <circle cx="6" cy="6" r="4.5" fill={COLOR.running} />}
      {kind === "off" && <circle cx="6" cy="6" r="3.8" fill="none" stroke={COLOR.off} strokeWidth="2" />}
    </svg>
  );
}

const KIND: Record<string, Kind> = {
  // candidates and skills
  promoted: "good",
  validated: "good",
  rejected: "critical",
  invalid: "critical",
  denied: "critical",
  rolled_back: "critical",
  awaiting_approval: "warning",
  pending: "warning",
  approved: "good",
  screening: "running",
  confirming: "running",
  in_trial: "running",
  // runs
  finished: "good",
  agent_error: "critical",
  env_error: "warning",
  budget_exceeded: "warning",
  safety_stop: "critical",
  // decisions, memory, hypotheses
  promote: "good",
  continue: "good",
  reject: "critical",
  active: "good",
  supported: "good",
  refuted: "critical",
};

export function Status({ of }: { of: string }) {
  return (
    <span className="whitespace-nowrap">
      <Mark kind={KIND[of] ?? "off"} />
      {words(of)}
    </span>
  );
}

export function Passed({ of }: { of: boolean | null }) {
  if (of === null) return <span className="text-ink-2">not graded</span>;
  return (
    <span className="whitespace-nowrap">
      <Mark kind={of ? "good" : "critical"} />
      {of ? "passed" : "failed"}
    </span>
  );
}

/** One figure with its name. The reason stands in when there is no value. */
export function Figure({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="figure min-w-0 pt-2.5">
      <dt className="text-[13px] text-ink-2">{label}</dt>
      <dd>
        <span className="block text-[28px] leading-[1.25] font-semibold tracking-[-0.02em] tabular-nums">
          <Rise key={String(value)}>{value}</Rise>
        </span>
        {note !== undefined && note !== null && <span className="block text-[13px] text-ink-2">{note}</span>}
      </dd>
    </div>
  );
}

export function MetricFigure(props: {
  label: string;
  of: Metric | null | undefined;
  show: (x: number) => string;
  note?: ReactNode;
}) {
  const { text, note } = metric(props.of, props.show);
  return <Figure label={props.label} value={text} note={note ?? props.note} />;
}

export function Figures({ children }: { children: ReactNode }) {
  return <dl className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-3 xl:grid-cols-6">{children}</dl>;
}

export function Facts({ rows }: { rows: readonly (readonly [string, ReactNode])[] }) {
  return (
    <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-5 gap-y-1">
      {rows.map(([name, value]) => (
        <div key={name} className="contents">
          <dt className="text-ink-2">{name}</dt>
          <dd className="min-w-0 [overflow-wrap:anywhere]">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Choice({
  label,
  value,
  options,
  onChange,
  all = "All",
}: {
  label: string;
  value: string;
  options: readonly (string | readonly [string, string])[];
  onChange: (value: string) => void;
  /** Text of the empty choice; null if one must be chosen. */
  all?: string | null;
}) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-[13px] text-ink-2">
      {label}
      <select className="field text-[14px] text-ink" value={value} onChange={(e) => onChange(e.target.value)}>
        {all !== null && <option value="">{all}</option>}
        {options.map((o) => {
          const [id, text] = typeof o === "string" ? [o, words(o)] : o;
          return (
            <option key={id} value={id}>
              {text}
            </option>
          );
        })}
      </select>
    </label>
  );
}

export function Hash({ of }: { of: string }) {
  return (
    <Link href={`/lineage?version=${encodeURIComponent(of)}`} title={of} className="font-mono text-[12.5px] underline">
      {shortHash(of)}
    </Link>
  );
}

export function RunLink({ id, children }: { id: string; children?: ReactNode }) {
  return (
    <Link href={`/debugger/${id}`} className="underline">
      {children ?? <span className="font-mono text-[12.5px]">{id.slice(-8)}</span>}
    </Link>
  );
}

export function More({ of }: { of: { more: (() => void) | null } }) {
  if (of.more === null) return null;
  return (
    <button type="button" className="btn mt-3" onClick={of.more}>
      Load more
    </button>
  );
}

/** Wide tables scroll inside their own box, never the page. */
export function Scroll({ children, label }: { children: ReactNode; label: string }) {
  return (
    <div role="region" aria-label={label} tabIndex={0} className="overflow-x-auto">
      {children}
    </div>
  );
}

export function Diff({ of }: { of: string }) {
  return of.split("\n").map((line, i) => {
    const added = line.startsWith("+") && !line.startsWith("+++");
    const removed = line.startsWith("-") && !line.startsWith("---");
    const color = added ? "var(--good)" : removed ? "var(--critical)" : undefined;
    return (
      <span
        key={i}
        className={`block ${line.startsWith("@@") || line.startsWith("diff ") ? "text-ink-2" : ""}`}
        style={color === undefined ? undefined : { background: `color-mix(in srgb, ${color} 14%, transparent)` }}
      >
        {line === "" ? " " : line}
      </span>
    );
  });
}

export function Changes({ of }: { of: readonly { path: string; before?: unknown; after?: unknown }[] }) {
  if (of.length === 0) return <p className="text-ink-2">No differences from its parent.</p>;
  const show = (x: unknown) => (x === undefined || x === null ? "" : typeof x === "string" ? x : JSON.stringify(x, null, 2));
  return (
    <ul className="space-y-4">
      {of.map((c) => (
        <li key={c.path}>
          <p className="font-mono text-[12.5px]">{c.path}</p>
          <pre className="code mt-1 max-h-96 overflow-y-auto bg-sunk px-3 py-2" tabIndex={0}>
            <Diff of={lineDiff(show(c.before), show(c.after))} />
          </pre>
        </li>
      ))}
    </ul>
  );
}
