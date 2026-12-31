"use client";
import { useMemo, useState } from "react";
import { Choice, Empty, Load, More, PageHead, Panel, RunLink, Scroll, Status } from "@/components/ui";
import { query, type Schemas, useApi, usePages } from "@/lib/api";
import { count, percent, points, when, words } from "@/lib/format";
import { connected } from "@/lib/graph";
import { useParam } from "@/lib/params";

const TYPES = [
  ["episodic", "Episodic", "What happened in one training run."],
  ["semantic", "Semantic", "Lessons drawn from several runs with the same pattern."],
  ["procedural", "Skills", "Reusable procedures. An agent may only use one that passed its trial."],
  ["improvement", "Improvement", "Which changes to the agent were tried, and their verified reward."],
] as const;

export default function MemoryView() {
  const [type, setType] = useParam("type");
  const [scope, setScope] = useParam("scope");
  const summary = useApi<Schemas["MemorySummary"][]>("/memory/summary");
  const skills = useApi<Schemas["Page_SkillOut_"]>("/skills?limit=200");
  const policies = useApi<Schemas["PolicyFamily"][]>("/learning-policies");
  const at = TYPES.find(([id]) => id === type) ?? TYPES[0];
  const scopes = [
    ...new Set([
      ...(summary.data ?? []).map((s) => s.scope),
      ...(skills.data?.items ?? []).map((s) => s.scope),
      ...(policies.data ?? []).map((p) => p.family),
    ]),
  ].filter((s): s is string => s !== null);
  const total = (id: string): number | null => {
    if (id === "procedural")
      return skills.data === null ? null : skills.data.items.filter((s) => scope === "" || s.scope === scope).length;
    if (id === "improvement") return null;
    if (summary.data === null) return null;
    return summary.data.filter((s) => s.memory_type === id && (scope === "" || s.scope === scope)).reduce((n, s) => n + s.items, 0);
  };
  return (
    <>
      <PageHead
        title="Memory"
        controls={<Choice label="Experiment" value={scope} options={scopes.map((s) => [s, s] as const)} onChange={setScope} />}
      >
        What the agent has kept from its runs, and where each item came from. Experiments never share memory.
      </PageHead>
      <div role="tablist" aria-label="Memory type" className="mb-6 flex flex-wrap gap-x-7 border-b border-rule-strong">
        {TYPES.map(([id, name]) => {
          const n = total(id);
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={at[0] === id}
              className="tab aria-selected:font-semibold"
              onClick={() => setType(id)}
            >
              {name} {n !== null && <span className="font-normal text-ink-2 tabular-nums">{count(n)}</span>}
            </button>
          );
        })}
      </div>
      <div className="space-y-6">
        <Panel title={at[1]} note={at[2]}>
          {at[0] === "procedural" ? (
            <Skills of={skills} scope={scope} />
          ) : at[0] === "improvement" ? (
            <Improvement families={(policies.data ?? []).map((p) => p.family).filter((f) => scope === "" || f === scope)} loaded={policies.data !== null} />
          ) : (
            <Items key={at[0]} type={at[0]} scope={scope} />
          )}
        </Panel>
        <Relations scope={scope} />
      </div>
    </>
  );
}

function Items({ type, scope }: { type: string; scope: string }) {
  const found = usePages<Schemas["MemoryOut"]>(`/memory${query({ memory_type: type, scope, limit: 30 })}`);
  return (
    <Load of={found}>
      {(rows) =>
        rows.length === 0 ? (
          <Empty title={`No ${type} memory`}>
            {type === "semantic"
              ? "Lessons are written when a pattern shows up in enough runs (B2 and later)."
              : "Written after each training run of an experiment with memory (B1 and later)."}
          </Empty>
        ) : (
          <>
            <Scroll label="Memory items">
              <table className="table">
                <thead>
                  <tr>
                    <th>Item</th>
                    <th>Status</th>
                    <th className="num">Confidence</th>
                    <th className="num">Times retrieved</th>
                    <th>Valid from</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((m) => (
                    <tr key={m.item.item_id}>
                      <td className="min-w-[320px]">
                        <p className="max-w-[75ch] whitespace-pre-wrap">{m.text}</p>
                        <p className="text-[13px] text-ink-2">
                          version {m.item.version}, from {m.item.provenance.length}{" "}
                          {m.item.provenance.length === 1 ? "source" : "sources"}
                          {m.item.memory_type === "episodic" && (
                            <>
                              , <RunLink id={m.item.trajectory_id}>its run</RunLink>
                            </>
                          )}
                        </p>
                      </td>
                      <td>
                        <Status of={m.item.status ?? "active"} />
                      </td>
                      <td className="num">{percent(m.item.confidence)}</td>
                      <td className="num">{count(m.retrievals)}</td>
                      <td className="whitespace-nowrap">{when(m.item.valid_from)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
            <More of={found} />
          </>
        )
      }
    </Load>
  );
}

function Skills({ of, scope }: { of: ReturnType<typeof useApi<Schemas["Page_SkillOut_"]>>; scope: string }) {
  return (
    <Load of={of}>
      {(page) => {
        const rows = page.items.filter((s) => scope === "" || s.scope === scope);
        if (rows.length === 0) return <Empty title="No skill has been proposed">Skills are extracted from recurring patterns (B2 and later).</Empty>;
        return (
          <ul className="divide-y divide-rule">
            {rows.map(({ skill, trials, created_at }) => (
              <li key={skill.skill_id} className="grid gap-x-10 gap-y-3 py-4 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
                <div>
                  <p className="font-mono text-[13px] font-medium">{skill.name}</p>
                  <p className="max-w-[70ch]">{skill.description}</p>
                  <p className="mt-1 max-w-[70ch] text-ink-2">Use when: {skill.trigger.description}</p>
                  <ol className="mt-2 list-decimal space-y-0.5 pl-5">
                    {skill.steps.map((step, i) => (
                      <li key={i}>
                        {step.description} <span className="font-mono text-[12.5px] text-ink-2">{step.tool}</span>
                      </li>
                    ))}
                  </ol>
                </div>
                <div>
                  <p>
                    <Status of={skill.validation_status ?? "proposed"} /> <span className="text-ink-2">since {when(created_at)}</span>
                  </p>
                  {trials.length === 0 && <p className="text-ink-2">Not tried yet.</p>}
                  {trials.map((t) => (
                    <div key={t.trial_id} className="mt-2">
                      <p>{t.reason}</p>
                      <p className="text-[13px] text-ink-2">
                        {points(t.paired_diff)} with the skill, used in {t.invocations} runs, {t.regressions} regressions
                      </p>
                      <ul className="mt-1 text-[13px]">
                        {t.pairs.map((p) => (
                          <li key={p.task_id}>
                            {p.task_id}: <RunLink id={p.with_trajectory_id}>with, {p.with_passed ? "passed" : "failed"}</RunLink>;{" "}
                            <RunLink id={p.without_trajectory_id}>without, {p.without_passed ? "passed" : "failed"}</RunLink>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              </li>
            ))}
          </ul>
        );
      }}
    </Load>
  );
}

function Improvement({ families, loaded }: { families: string[]; loaded: boolean }) {
  if (loaded && families.length === 0)
    return <Empty title="No improvement episode">Written by experiments that evolve their agent (B3, B4 and the ablations).</Empty>;
  return (
    <div className="space-y-5">
      {families.map((f) => (
        <Episodes key={f} family={f} />
      ))}
    </div>
  );
}

function Episodes({ family }: { family: string }) {
  const detail = useApi<Schemas["PolicyDetail"]>(`/learning-policies/${family}`);
  return (
    <div>
      <h3 className="mb-1">{family}</h3>
      <Load of={detail}>
        {(d) =>
          d.episodes.length === 0 ? (
            <p className="text-ink-2">No choice made yet.</p>
          ) : (
            <Scroll label={`Improvement episodes of ${family}`}>
              <table className="table">
                <thead>
                  <tr>
                    <th className="num">Gen.</th>
                    <th>Strategy</th>
                    <th>Change</th>
                    <th className="num">Verified reward</th>
                  </tr>
                </thead>
                <tbody>
                  {d.episodes.map((e) => (
                    <tr key={e.choice_id}>
                      <td className="num">{e.generation}</td>
                      <td className="whitespace-nowrap">{words(e.arm)}</td>
                      <td className="min-w-[260px]">{e.candidates.map((c) => `${c.description} (${words(c.status)})`).join("; ") || "no usable proposal"}</td>
                      <td className="num">{e.reward === null ? "none" : e.reward.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
          )
        }
      </Load>
    </div>
  );
}

const COLUMNS: readonly (readonly [string, readonly string[]])[] = [
  ["Runs", ["trajectory"]],
  ["Experiences", ["experience"]],
  ["Patterns", ["cluster"]],
  ["Memory items", ["episodic", "semantic", "procedural", "improvement", "knowledge", "skill", "candidate", "improvement_episode"]],
];
const [NW, NH, GAP] = [214, 26, 80];

function Relations({ scope }: { scope: string }) {
  const graph = useApi<Schemas["Graph"]>(`/memory/graph${query({ scope })}`);
  return (
    <Panel title="Where knowledge came from" note="Each line leads from a source to what was derived from it. Select an entry to follow its trail.">
      <Load of={graph}>
        {(g) => (g.edges.length === 0 ? <Empty title="Nothing to relate yet">Every memory item will link to the runs behind it.</Empty> : <Trail of={g} />)}
      </Load>
    </Panel>
  );
}

/** Columns by stage. Each entry stands near the middle of its sources, which keeps the lines short. */
function arrange(of: Schemas["Graph"]) {
  const height = new Map<string, number>();
  return COLUMNS.map(([name, kinds]) => {
    const nodes = of.nodes.filter((n) => kinds.includes(n.kind));
    const want = new Map(
      nodes.map((n, i) => {
        const from = of.edges.flatMap((e) => (e.target === n.id && height.has(e.source) ? [height.get(e.source) ?? 0] : []));
        return [n.id, from.length === 0 ? i : from.reduce((a, b) => a + b, 0) / from.length];
      }),
    );
    nodes.sort((a, b) => (want.get(a.id) ?? 0) - (want.get(b.id) ?? 0));
    nodes.forEach((n, i) => height.set(n.id, i));
    return { name, nodes };
  }).filter((c) => c.nodes.length > 0);
}

function Trail({ of }: { of: Schemas["Graph"] }) {
  const [at, setAt] = useState<string | null>(null);
  const lit = useMemo(() => (at === null ? null : connected(at, of.edges)), [at, of]);
  const columns = useMemo(() => arrange(of), [of]);
  const place = new Map(columns.flatMap((c, i) => c.nodes.map((n, j) => [n.id, { x: i * (NW + GAP), y: 30 + j * (NH + 6) }] as const)));
  const height = 34 + Math.max(...columns.map((c) => c.nodes.length)) * (NH + 6);
  const picked = of.nodes.find((n) => n.id === at);
  return (
    <>
      {of.truncated && <p className="mb-2 text-ink-2">Only the newest items are drawn. Choose an experiment to see all of its items.</p>}
      <div role="region" aria-label="Knowledge graph" tabIndex={0} className="max-h-[520px] overflow-auto">
        <div className="relative" style={{ width: columns.length * (NW + GAP) - GAP, height }}>
          <svg aria-hidden className="absolute inset-0 h-full w-full">
            {of.edges.map((e, i) => {
              const [a, b] = [place.get(e.source), place.get(e.target)];
              if (a === undefined || b === undefined) return null;
              const [x1, y1, x2, y2] = [a.x + NW, a.y + NH / 2, b.x, b.y + NH / 2];
              const d = `M${x1} ${y1}C${x1 + 40} ${y1} ${x2 - 40} ${y2} ${x2} ${y2}`;
              const on = lit !== null && lit.has(e.source) && lit.has(e.target);
              return (
                <g key={i} fill="none">
                  <path
                    d={d}
                    pathLength={1}
                    className="edge draw"
                    stroke={on ? "var(--accent)" : "var(--rule-strong)"}
                    strokeWidth={1}
                    opacity={lit === null ? 0.6 : on ? 1 : 0.15}
                  />
                  {on && <path d={d} className="flow" stroke="var(--accent)" strokeWidth={2} />}
                </g>
              );
            })}
          </svg>
          {columns.map((c, i) => (
            <p key={c.name} className="absolute top-0 text-[13px] text-ink-2" style={{ left: i * (NW + GAP) }}>
              {c.name} ({c.nodes.length})
            </p>
          ))}
          {of.nodes.map((n) => {
            const p = place.get(n.id);
            if (p === undefined) return null;
            return (
              <button
                key={n.id}
                type="button"
                title={n.label}
                aria-pressed={at === n.id}
                onClick={() => setAt(at === n.id ? null : n.id)}
                className="node absolute truncate px-2 text-left text-[13px] aria-pressed:font-medium"
                style={{ left: p.x, top: p.y, width: NW, height: NH, opacity: lit === null || lit.has(n.id) ? 1 : 0.35 }}
              >
                {words(n.label)}
              </button>
            );
          })}
        </div>
      </div>
      <div aria-live="polite" className="mt-3 min-h-6">
        {picked !== undefined && (
          <p className="max-w-[80ch]">
            <span className="text-ink-2">{words(picked.kind)}:</span> {picked.label}{" "}
            {picked.kind === "trajectory" && <RunLink id={picked.id}>open the run</RunLink>}
          </p>
        )}
      </div>
    </>
  );
}
