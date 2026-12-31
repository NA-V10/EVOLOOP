"use client";
import Link from "next/link";
import { useState } from "react";
import { Bars } from "@/components/charts";
import { Choice, Empty, Load, More, PageHead, Panel, RunLink, Status } from "@/components/ui";
import { query, type Schemas, useApi, usePages } from "@/lib/api";
import { CATEGORIES, experimentOptions } from "@/lib/domain";
import { count, percent, when, words } from "@/lib/format";
import { useParam } from "@/lib/params";

type Row = Schemas["ExperienceOut"];

export default function ExperienceView() {
  const [experiment, setExperiment] = useParam("experiment");
  const [kind, setKind] = useParam("kind");
  const [category, setCategory] = useParam("category");
  const [cluster, setCluster] = useParam("cluster");
  const experiments = useApi<Schemas["ExperimentOut"][]>("/experiments");
  const clusters = useApi<Schemas["ClusterOut"][]>(`/experiences/clusters${query({ experiment_id: experiment })}`);
  const found = usePages<Row>(
    `/experiences${query({ experiment_id: experiment, kind, category, cluster_id: cluster, limit: 20 })}`,
  );
  return (
    <>
      <PageHead
        title="Experience"
        controls={
          <>
            <Choice label="Experiment" value={experiment} options={experimentOptions(experiments.data)} onChange={setExperiment} />
            <Choice label="Kind" value={kind} options={["failure", "success", "inefficiency"]} onChange={setKind} />
            <Choice label="Category" value={category} options={CATEGORIES} onChange={setCategory} />
          </>
        }
      >
        What was learned from finished runs. A cause is a hypothesis with evidence, never a verified fact.
      </PageHead>
      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <Panel title="Recurring patterns" note="Similar failures and detours, grouped. Lessons and skills are built from these.">
          <Load of={clusters}>
            {(rows) =>
              rows.length === 0 ? (
                <Empty title="No recurring pattern">Patterns form when learning consolidates several runs (B2 and later).</Empty>
              ) : (
                <>
                  <Bars show={count} rows={byCategory(rows)} />
                  <ul className="mt-5 divide-y divide-rule border-t border-rule">
                    {rows.slice(0, 20).map((c) => (
                      <li key={c.cluster_id} className="flex justify-between gap-4 py-2">
                        <span className="min-w-0">
                          {words(c.category)}, {c.experiences} {c.experiences === 1 ? "time" : "times"} in {c.trajectories}{" "}
                          {c.trajectories === 1 ? "run" : "runs"}
                          <span className="block text-[13px] text-ink-2">
                            {c.tasks.join(", ")}
                            {experiment === "" && c.scope !== null && ` (${c.scope})`}
                          </span>
                        </span>
                        <button
                          type="button"
                          aria-pressed={cluster === c.cluster_id}
                          className="shrink-0 self-start underline underline-offset-3 aria-pressed:font-semibold"
                          onClick={() => setCluster(cluster === c.cluster_id ? "" : c.cluster_id)}
                        >
                          {cluster === c.cluster_id ? "Show all" : "Show these"}
                        </button>
                      </li>
                    ))}
                  </ul>
                </>
              )
            }
          </Load>
        </Panel>
        <Panel title="Experiences" note="Newest first.">
          <Load of={found}>
            {(rows) =>
              rows.length === 0 ? (
                <Empty title="Nothing matches">
                  Experiences come from analysing training runs. Pilot, selection and test runs are never learned from.
                </Empty>
              ) : (
                <>
                  <ul className="divide-y divide-rule">
                    {rows.map((r) => (
                      <Item key={r.experience.experience_id} of={r} />
                    ))}
                  </ul>
                  <More of={found} />
                </>
              )
            }
          </Load>
        </Panel>
      </div>
    </>
  );
}

/** Several clusters can share a category: experiments never share patterns. */
function byCategory(all: readonly Schemas["ClusterOut"][]) {
  const total = new Map<string, number>();
  for (const c of all) total.set(c.category, (total.get(c.category) ?? 0) + c.experiences);
  return [...total].sort((a, b) => b[1] - a[1]).map(([id, value]) => ({ id, label: words(id), value }));
}

function Item({ of }: { of: Row }) {
  const e = of.experience;
  const [open, setOpen] = useState(false);
  return (
    <li className="py-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4">
        <p className="font-medium">
          {e.kind === "success" ? "Success" : words(e.category ?? "other").replace(/^./, (c) => c.toUpperCase())}
          {e.kind === "inefficiency" && <span className="font-normal text-ink-2"> (detour)</span>}
        </p>
        <p className="text-[13px] text-ink-2">
          <RunLink id={e.trajectory_id}>{of.task_id}</RunLink>, {when(of.created_at)}
        </p>
      </div>
      <p className="max-w-[75ch]">{e.root_cause_hypothesis}</p>
      {e.lesson != null && (
        <p className="mt-1 max-w-[75ch]">
          <span className="text-ink-2">Lesson:</span> {e.lesson}
        </p>
      )}
      <p className="mt-1 text-[13px] text-ink-2">
        <Status of={e.status} />, confidence {percent(e.confidence)}, found by {e.analyzer === "llm" ? "the model" : words(e.analyzer)}
        {e.analyzer === "deterministic" ? " rules" : ""}, attributed to {words(e.attribution)}.{" "}
        <button type="button" className="underline underline-offset-3" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Hide evidence" : `Evidence (${e.evidence.length})`}
        </button>
      </p>
      {open && (
        <ul className="wipe mt-2 space-y-1 border-l-2 border-rule-strong pl-4 text-[13px]">
          {e.evidence.map((x, i) => (
            <li key={i}>
              <Link className="underline" href={`/debugger/${x.trajectory_id}#e${x.seq}`}>
                Event {x.seq}
              </Link>
              {x.note !== "" && <>: {x.note}</>}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}
