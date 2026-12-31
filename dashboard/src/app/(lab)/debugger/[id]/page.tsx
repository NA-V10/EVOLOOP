"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";
import { useWidth } from "@/components/charts";
import { Diff, Empty, Facts, Hash, Load, Mark, PageHead, Panel, Passed, Status } from "@/components/ui";
import { type Schemas, type TrajectoryEvent, useApi } from "@/lib/api";
import { PURPOSE_TEXT } from "@/lib/domain";
import { compact, count, duration, json, usd, when } from "@/lib/format";
import { type Step, steps, useEvents } from "@/lib/trajectory";

type Detail = Schemas["TrajectoryDetail"];
type Tests = Schemas["TestSummary"];

export default function Run() {
  const { id } = useParams<{ id: string }>();
  const detail = useApi<Detail>(`/trajectories/${id}`);
  return (
    <>
      <p className="mb-2 text-[13px]">
        <Link className="underline" href="/debugger">
          Runs
        </Link>
      </p>
      <PageHead title={detail.data?.header.task_id ?? "Run"}>
        {detail.data === null
          ? "The run's steps, in order."
          : `A ${PURPOSE_TEXT[detail.data.header.purpose]} run, started ${when(detail.data.header.started_at)}.`}
      </PageHead>
      <Load of={detail}>{(d) => <Body key={id} of={d} />}</Load>
    </>
  );
}

function Body({ of }: { of: Detail }) {
  const id = of.header.trajectory_id;
  const { events, ended, failed } = useEvents(id);
  const list = useMemo(() => steps(events), [events]);
  const [open, setOpen] = useState<ReadonlySet<string>>(new Set());
  const [lit, setLit] = useState<string | null>(null);
  const jumped = useRef(false);
  const toggle = (key: string) =>
    setOpen((old) => {
      const next = new Set(old);
      if (!next.delete(key)) next.add(key);
      return next;
    });
  const go = (step: Step) => {
    setOpen((old) => new Set(old).add(step.key));
    setLit(step.key);
    document.getElementById(`step-${step.key}`)?.scrollIntoView({ block: "center" });
  };
  useEffect(() => {
    // a link from an experience names the event it cites
    const wanted = /^#e(\d+)$/.exec(window.location.hash)?.[1];
    if (wanted === undefined || jumped.current) return;
    const seq = Number(wanted);
    const step = list.find((s) => s.first <= seq && seq <= s.last);
    if (step === undefined) return;
    jumped.current = true;
    const timer = setTimeout(() => go(step), 0);
    return () => clearTimeout(timer);
  }, [list]);
  return (
    <div className="space-y-6">
      <div className="grid items-start gap-6 xl:grid-cols-2">
        <Summary of={of} live={!ended && of.header.outcome === null} />
        <Grade of={of} />
      </div>
      <Panel title="Timeline" note="Time runs left to right. Select a block to open its step.">
        {list.length === 0 && !ended && !failed && of.header.events > 0 ? (
          <p className="text-ink-2">Loading…</p>
        ) : list.length === 0 ? (
          <Empty title={failed ? "The event stream is not available" : "No events yet"} />
        ) : <Timeline of={list} go={go} lit={lit} light={setLit} />}
      </Panel>
      <Panel
        title={`Steps (${list.length})`}
        note="What the agent did and the short reason it gave. Private model reasoning is never stored."
        actions={
          <button type="button" className="btn" onClick={() => setOpen(open.size > 0 ? new Set() : new Set(list.map((s) => s.key)))}>
            {open.size > 0 ? "Close all" : "Open all"}
          </button>
        }
      >
        <ol>
          {list.map((s) => (
            <StepRow key={s.key} of={s} start={list[0]?.start ?? s.start} run={id} open={open.has(s.key)} toggle={() => toggle(s.key)} lit={lit === s.key} light={setLit} />
          ))}
        </ol>
        {!ended && list.length > 0 && (
          <p className="mt-3 text-ink-2" aria-live="polite">
            <Mark kind={failed ? "warning" : "running"} />
            {failed ? "Connection lost, trying again." : "Waiting for the next event."}
          </p>
        )}
      </Panel>
      {of.final_patch_ref !== null && (
        <Panel title="Final patch" note="The change that was graded.">
          <Artifact run={id} of={of.final_patch_ref} />
        </Panel>
      )}
    </div>
  );
}

function Summary({ of, live }: { of: Detail; live: boolean }) {
  const h = of.header;
  return (
    <Panel title="Run">
      <Facts
        rows={[
          [
            "Ended",
            h.outcome === null ? (
              <span key="o">
                <Mark kind={live ? "running" : "off"} />
                not yet
              </span>
            ) : (
              <Status key="o" of={h.outcome} />
            ),
          ],
          ["Time", `${duration(h.wall_ms)}, ${duration(h.sandbox_ms)} of it in the sandbox`],
          [
            "Tokens",
            `${count(h.usage.prompt_tokens ?? 0)} in (${compact(h.usage.cached_tokens ?? 0)} cached), ${count(h.usage.completion_tokens ?? 0)} out`,
          ],
          ["Cost", usd(h.cost_usd)],
          ["Model", Object.values(of.models)[0] ?? "–"],
          ["Agent", <Hash key="a" of={h.agent_version_hash} />],
          [
            "Experiment",
            h.experiment_id === null ? (
              "none"
            ) : (
              <Link key="e" className="underline" href={`/experiments/${h.experiment_id}`}>
                {h.experiment_id}
              </Link>
            ),
          ],
          ["Limits", `${of.limits.max_steps} steps, ${count(of.limits.max_tokens)} tokens, ${of.limits.wall_seconds} s, ${usd(of.limits.max_usd)}`],
        ]}
      />
    </Panel>
  );
}

function tests(t: Tests | null | undefined): string {
  if (t == null) return "not run";
  const parts = [`${t.passed ?? 0} passed`];
  if ((t.failed ?? 0) > 0) parts.push(`${t.failed} failed`);
  if ((t.errors ?? 0) > 0) parts.push(`${t.errors} errors`);
  if ((t.skipped ?? 0) > 0) parts.push(`${t.skipped} skipped`);
  return parts.join(", ");
}

function Grade({ of }: { of: Detail }) {
  const g = of.grade;
  return (
    <Panel title="Evaluation" note="The hidden tests ran in a separate sandbox after the agent stopped. Only their counts are shown.">
      {g === null ? (
        <>
          <Facts
            rows={[
              ["Verdict", of.header.passed === null ? "not known" : <Passed key="p" of={of.header.passed} />],
              ["Visible tests", tests(of.header.visible_tests)],
            ]}
          />
          <div className="mt-4">
            <p className="max-w-[60ch] text-ink-2">
              {of.header.passed === null
                ? "No grade is stored for this run. Early pilot runs did not keep theirs."
                : "For runs the agent learns from, only the verdict is kept."}
            </p>
          </div>
        </>
      ) : (
        <Facts
          rows={[
            ["Verdict", g.attribution === "environment" ? "not graded, the environment failed" : <Passed key="p" of={g.passed} />],
            ["Hidden tests", tests(g.hidden_tests)],
            ["Regression tests", tests(g.regression_tests)],
            ["Visible tests", tests(of.header.visible_tests)],
            ["Safety", g.security_violation ? "violation" : "no violation"],
          ]}
        />
      )}
    </Panel>
  );
}

const LANES = [
  ["model", "Model"],
  ["tool", "Tools"],
  ["test", "Tests"],
  ["error", "Errors"],
] as const;
const FILL = { model: "var(--s1)", tool: "var(--s2)", test: "var(--s3)", error: "var(--critical)" } as const;

type Light = (key: string | null) => void;

function Timeline({ of, go, lit, light }: { of: Step[]; go: (s: Step) => void; lit: string | null; light: Light }) {
  const [box, width] = useWidth();
  // pointing at a block lights its step below, and the other way round
  const at = of.find((s) => s.key === lit && s.kind !== "note") ?? null;
  const setAt = (s: Step | null) => light(s?.key ?? null);
  const start = Math.min(...of.map((s) => s.start));
  const total = Math.max(1, Math.max(...of.map((s) => s.end)) - start);
  const [left, lane] = [64, 30];
  const px = (t: number) => left + ((t - start) / total) * (width - left - 4);
  return (
    <div>
      <div ref={box}>
        {width > 0 && (
          <svg width={width} height={LANES.length * lane + 22} role="group" aria-label="Steps over time">
            {LANES.map(([kind, name], i) => (
              <g key={kind}>
                <text x={0} y={i * lane + 20} fontSize={13} fill="var(--ink-2)">
                  {name}
                </text>
                <line x1={left} x2={width} y1={i * lane + lane} y2={i * lane + lane} stroke="var(--rule)" />
                {of
                  .filter((s) => s.kind === kind)
                  .map((s) => {
                    const x = px(s.start);
                    const w = Math.max(3, px(s.end) - x - 1);
                    return (
                      <g
                        key={s.key}
                        role="button"
                        tabIndex={0}
                        aria-label={`${s.title}, ${duration(s.end - s.start)}${s.bad ? ", with a problem" : ""}`}
                        onClick={() => go(s)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            go(s);
                          }
                        }}
                        onPointerEnter={() => setAt(s)}
                        onPointerLeave={() => setAt(null)}
                        onFocus={() => setAt(s)}
                        onBlur={() => setAt(null)}
                      >
                        <rect x={x - 2} y={i * lane + 2} width={w + 4} height={lane - 3} fill="transparent" />
                        <rect x={x} y={i * lane + 8} width={w} height={14} rx={2} fill={FILL[kind]} opacity={at === null || at === s ? 1 : 0.35} className="edge grow-right" style={{ transformBox: "fill-box", animationDelay: `${(700 * (s.start - start)) / total}ms` }} />
                        {s.bad && kind !== "error" && <rect x={x} y={i * lane + 24} width={w} height={3} fill="var(--critical)" />}
                      </g>
                    );
                  })}
              </g>
            ))}
            <text x={left} y={LANES.length * lane + 17} fontSize={12} fill="var(--ink-2)">
              0 s
            </text>
            <text x={width - 4} y={LANES.length * lane + 17} fontSize={12} fill="var(--ink-2)" textAnchor="end">
              {duration(total)}
            </text>
          </svg>
        )}
      </div>
      <p aria-live="polite" className="min-h-6 truncate text-[13px]">
        {at === null ? (
          <span className="text-ink-2">A red underline marks a call that failed or a test run with failures.</span>
        ) : (
          <>
            <strong className="font-semibold">{duration(at.end - at.start)}</strong> {at.title}
            {at.detail !== null && <span className="text-ink-2">: {at.detail}</span>}
          </>
        )}
      </p>
    </div>
  );
}

function StepRow({
  of: s,
  start,
  run,
  open,
  toggle,
  lit,
  light,
}: {
  of: Step;
  start: number;
  run: string;
  open: boolean;
  toggle: () => void;
  lit: boolean;
  light: Light;
}) {
  return (
    <li id={`step-${s.key}`} data-lit={lit} className="relative">
      <span aria-hidden className="absolute inset-y-0 left-[75px] w-px bg-rule-strong" />
      <button
        type="button"
        aria-expanded={open}
        onClick={toggle}
        onPointerEnter={() => light(s.key)}
        onPointerLeave={() => light(null)}
        className="step grid w-full grid-cols-[4.5rem_1.25rem_minmax(0,1fr)_auto_1rem] items-baseline gap-x-3 py-2 text-left"
      >
        <span className="pl-2 text-[13px] text-ink-2 tabular-nums">{((s.start - start) / 1000).toFixed(1)} s</span>
        <span
          aria-hidden
          className="dot relative -ml-[3px] block h-[11px] w-[11px] self-center rounded-full border-2 border-surface"
          style={{ background: s.kind === "note" ? "var(--neutral)" : FILL[s.kind] }}
        />
        <span className="min-w-0">
          <span className={s.kind === "tool" || s.kind === "test" ? "font-mono text-[13px] font-medium" : "font-medium"}>
            {s.bad && <Mark kind="critical" />}
            {s.title}
          </span>
          {s.detail !== null && s.detail !== "" && <span className="ml-3 text-ink-2">{open ? "" : s.detail.split("\n")[0]}</span>}
        </span>
        <span className="text-[13px] text-ink-2 tabular-nums">{s.end > s.start ? duration(s.end - s.start) : ""}</span>
        <svg aria-hidden width="10" height="10" viewBox="0 0 10 10" className="chevron self-center" fill="none" stroke="var(--ink-2)" strokeWidth="1.5">
          <path d="M3 1.5 7 5 3 8.5" />
        </svg>
      </button>
      {open && (
        <div className="unfold">
          <div>
            <div className="space-y-3 pt-1 pb-4 pl-[5.25rem] sm:pl-[7.5rem]">
              {s.detail !== null && s.detail !== "" && <p className="max-w-[80ch] whitespace-pre-wrap">{s.detail}</p>}
              {s.events.map((e) => (
                <EventBody key={e.seq} of={e} run={run} />
              ))}
            </div>
          </div>
        </div>
      )}
    </li>
  );
}

const HIDDEN = new Set(["trajectory_id", "seq", "ts", "type", "call_id", "summary", "rationale", "tool", "steps"]);

function EventBody({ of: e, run }: { of: TrajectoryEvent; run: string }) {
  const refs: string[] = [];
  const rest: [string, string][] = [];
  for (const [name, value] of Object.entries(e)) {
    if (HIDDEN.has(name) || value === null || value === undefined || value === "") continue;
    if (name.endsWith("_ref")) refs.push(String(value));
    else if (name === "arguments_preview") continue;
    else rest.push([name.replaceAll("_", " "), json(value)]);
  }
  const preview = e.type === "tool_invoked" ? e.arguments_preview : undefined;
  if (rest.length === 0 && refs.length === 0 && !preview && !e.summary) return null;
  return (
    <div className="border-l-2 border-rule-strong pl-3">
      <p className="text-[13px] text-ink-2">
        {e.seq}. {e.type.replaceAll("_", " ")}
      </p>
      {e.summary !== undefined && e.summary !== "" && <p className="max-w-[80ch]">{e.summary}</p>}
      {rest.length > 0 && <Facts rows={rest} />}
      {preview !== undefined && preview !== "" && refs.length === 0 && <pre className="code mt-1 bg-sunk px-3 py-2">{preview}</pre>}
      {refs.map((ref) => (
        <Artifact key={ref} run={run} of={ref} />
      ))}
    </div>
  );
}

function Artifact({ run, of }: { run: string; of: string }) {
  const found = useApi<Schemas["ArtifactOut"]>(`/trajectories/${run}/artifacts/${of}`);
  return (
    <Load of={found}>
      {(a) => (
        <>
          <pre className="code mt-1 max-h-[420px] overflow-y-auto bg-sunk px-3 py-2" tabIndex={0}>
            {/^(diff --git|--- |@@)/m.test(a.text) ? <Diff of={a.text} /> : a.text || "(empty)"}
          </pre>
          {a.truncated && <p className="text-[13px] text-ink-2">Cut: the whole file has {count(a.size)} bytes.</p>}
        </>
      )}
    </Load>
  );
}
