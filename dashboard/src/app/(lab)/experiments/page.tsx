"use client";
import Link from "next/link";
import { Intervals, Lines, WithTable } from "@/components/charts";
import { Choice, Empty, Load, Mark, PageHead, Panel, Scroll } from "@/components/ui";
import { type Schemas, useApi } from "@/lib/api";
import { armColor, armText } from "@/lib/domain";
import { count, percent, points, usd, when } from "@/lib/format";
import { useParam } from "@/lib/params";
import { useResults } from "@/lib/results";

type Experiment = Schemas["ExperimentOut"];
type Study = Schemas["StudyOut"];
type Span = { estimate: number; low: number; high: number };
/** The parts of a `study-report/1` document shown here (written by evoloop/experiments/analysis.py). */
type Report = {
  ci_level: number;
  missing_runs: string[];
  primary: string[];
  arms: { arm: string; seeds: number[]; P_final: Span | null; GG: Span | null; learning_usd: number[] }[];
  contrasts: {
    contrast_id: string;
    treatment: string;
    control: string;
    seeds: number[];
    reason?: string;
    delta_P?: Span;
    p_permutation?: number;
    p_runs?: number | null;
    p_holm?: number;
    p_runs_holm?: number | null;
    significant?: boolean;
  }[];
};

export default function Laboratory() {
  const experiments = useApi<Experiment[]>("/experiments");
  const studies = useApi<Study[]>("/studies");
  const [wanted, choose] = useParam("study");
  const study = studies.data?.find((s) => s.plan_hash === wanted) ?? studies.data?.[0];
  const recorded = (experiments.data ?? []).filter((e) => e.recorded);
  const earlier = (experiments.data ?? []).filter((e) => !e.recorded);
  return (
    <>
      <PageHead
        title="Experiments"
        controls={
          study === undefined ? undefined : (
            <Choice
              label="Study"
              all={null}
              value={study.plan_hash}
              options={(studies.data ?? []).map((s) => [s.plan_hash, `${s.name} (${s.kind})`] as const)}
              onChange={choose}
            />
          )
        }
      >
        Studies compare a fixed agent with learning agents on tasks none of them has seen. The comparison is fixed before the first run.
      </PageHead>
      <div className="space-y-6">
        <Load of={studies}>
          {() =>
            study === undefined ? (
              <Panel title="No study has run yet">
                <Empty
                  title="Comparisons with confidence intervals, cost and latency appear here."
                  command={
                    "evoloop experiment plan --name NAME --config B0.yaml --config B4.yaml --split SPLIT.yaml --out study.yaml\ngit commit study.yaml\nevoloop experiment run --study study.yaml --config B0.yaml --config B4.yaml --split SPLIT.yaml"
                  }
                />
              </Panel>
            ) : (
              <StudyView of={study} experiments={recorded.filter((e) => e.plan_hash === study.plan_hash).sort(byArm)} />
            )
          }
        </Load>
        {earlier.length > 0 && (
          <Panel
            title="Runs from before the experiment manager"
            note="Pilot learning runs of an early milestone. Only their trajectories are stored, so there are no graded results to compare."
          >
            <Table of={earlier} />
          </Panel>
        )}
      </div>
    </>
  );
}

const byArm = (a: Experiment, b: Experiment) => (a.arm ?? "").localeCompare(b.arm ?? "") || (a.seed ?? 0) - (b.seed ?? 0);

function StudyView({ of, experiments }: { of: Study; experiments: Experiment[] }) {
  const open = of.completed < of.planned;
  return (
    <div className="space-y-6">
      <Panel
        title={`${of.name}: ${of.completed} of ${of.planned} runs complete`}
        note={
          of.kind === "pilot"
            ? "A pilot study tests the procedure. It is not evidence for or against any hypothesis."
            : "A confirmatory study: its plan was committed before the first run."
        }
      >
        {open && (
          <p className="mb-3">
            <Mark kind="warning" />
            Test results are withheld until every planned run is complete, so nobody can react to them while the study runs.
          </p>
        )}
        {experiments.length > 0 ? <Table of={experiments} /> : <p className="text-ink-2">This report came from another machine&rsquo;s exports.</p>}
      </Panel>
      {!open && experiments.length > 0 && <Curves of={experiments} />}
      <Comparison of={of} open={open} />
    </div>
  );
}

function Table({ of }: { of: Experiment[] }) {
  return (
    <Scroll label="Experiments">
      <table className="table">
        <thead>
          <tr>
            <th>Experiment</th>
            <th>Arm</th>
            <th className="num">Generation</th>
            <th>State</th>
            <th className="num">Learning cost</th>
            <th className="num">Runs</th>
            <th className="num">Cost of runs</th>
            <th>Started</th>
          </tr>
        </thead>
        <tbody>
          {of.map((e) => (
            <tr key={e.experiment_id}>
              <td>
                <Link className="underline" href={`/experiments/${e.experiment_id}`}>
                  {e.experiment_id}
                </Link>
              </td>
              <td className="whitespace-nowrap">
                {e.arm === null ? (
                  "–"
                ) : (
                  <>
                    <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: armColor(e.arm) }} />
                    {e.arm} <span className="text-ink-2">{armText(e.arm)}</span>
                  </>
                )}
              </td>
              <td className="num">{e.generation === null ? "–" : `${e.generation} of ${e.generations}`}</td>
              <td className="whitespace-nowrap">
                {!e.recorded ? (
                  "trajectories only"
                ) : (
                  <>
                    <Mark kind={e.completed ? "good" : "off"} />
                    {e.completed ? "complete" : "not complete"}
                  </>
                )}
              </td>
              <td className="num">{usd(e.learning_usd)}</td>
              <td className="num">{count(e.runs)}</td>
              <td className="num">{usd(e.runs_usd)}</td>
              <td className="whitespace-nowrap">{when(e.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Scroll>
  );
}

function Curves({ of }: { of: Experiment[] }) {
  const results = useResults(of.map((e) => e.experiment_id));
  return (
    <Load of={results}>
      {(all) => {
        const rows = of.flatMap((e) => (all[e.experiment_id]?.checkpoints ?? []).map((c) => ({ e, c })));
        const line = (e: Experiment, x: (c: Schemas["CheckpointOut"]) => number) => ({
          id: `${e.arm} seed ${e.seed}`,
          name: e.arm ?? e.name,
          color: armColor(e.arm),
          points: (all[e.experiment_id]?.checkpoints ?? []).flatMap((c) => (c.success.value === null ? [] : [{ x: x(c), y: c.success.value }])),
        });
        return (
          <Panel title="Success on held-out tasks" note="One line per learning run. B0 never changes, so it is measured once and repeated. Equal lines cover each other; the table lists every run.">
            <WithTable
              chart={<Lines series={of.map((e) => line(e, (c) => c.generation))} max={1} xLabel="generation" yLabel="tasks solved" showX={String} showY={percent} height={280} />}
              table={
                <table className="table">
                  <thead>
                    <tr>
                      <th>Run</th>
                      <th className="num">Generation</th>
                      <th className="num">Success</th>
                      <th className="num">Learning cost</th>
                      <th className="num">Cost per test run</th>
                      <th className="num">Seconds per test run</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(({ e, c }) => (
                      <tr key={`${e.experiment_id}${c.generation}`}>
                        <td>
                          {e.arm} seed {e.seed}
                        </td>
                        <td className="num">{c.generation}</td>
                        <td className="num">{percent(c.success.value, 1)}</td>
                        <td className="num">{usd(c.learning_usd)}</td>
                        <td className="num">{usd(c.mean_run_usd)}</td>
                        <td className="num">{c.mean_run_ms === null ? "–" : (c.mean_run_ms / 1000).toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              }
            />
          </Panel>
        );
      }}
    </Load>
  );
}

function Comparison({ of, open }: { of: Study; open: boolean }) {
  const found = useApi<Schemas["StudyReport"]>(of.report ? `/studies/${of.plan_hash}/report` : null);
  const planned = of.plan === null ? [] : [...(of.plan.primary ?? []), ...(of.plan.exploratory ?? [])];
  if (!of.report)
    return (
      <Panel title="Statistical comparison">
        <Empty
          title={open ? "The study is not complete" : "No report has been written for this study"}
          command={open ? undefined : "evoloop experiment export --experiment ID ...\nevoloop experiment report --bundle var/exports/ID ... --out var/reports/NAME"}
        >
          {planned.length > 0 && <>Planned comparisons: {planned.map((c) => `${c.treatment} against ${c.control}`).join(", ")}.</>}
        </Empty>
      </Panel>
    );
  return (
    <Load of={found}>
      {({ report, file }) => {
        const r = report as unknown as Report;
        const level = `${Math.round(100 * r.ci_level)}% interval`;
        const done = r.contrasts.filter((c) => c.delta_P !== undefined);
        return (
          <div className="grid items-start gap-6 xl:grid-cols-2">
            <Panel title="Difference in success" note={`Final checkpoint, ${level}. Right of zero, the first arm solved more tasks.`}>
              <Intervals
                show={(x) => points(x)}
                rows={done.map((c) => ({
                  id: c.contrast_id,
                  label: `${c.treatment} − ${c.control}`,
                  ...(c.delta_P as Span),
                  note: r.primary.includes(c.contrast_id) ? "primary comparison" : "exploratory",
                }))}
              />
              <Scroll label="Tests">
                <table className="table mt-3">
                  <thead>
                    <tr>
                      <th>Comparison</th>
                      <th className="num">Difference</th>
                      <th className="num">p, over tasks</th>
                      <th className="num">p, over runs</th>
                      <th>Significant</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.contrasts.map((c) => (
                      <tr key={c.contrast_id}>
                        <td>
                          {c.treatment} − {c.control}
                        </td>
                        <td className="num">{c.delta_P === undefined ? c.reason : points(c.delta_P.estimate, 1)}</td>
                        <td className="num">{(c.p_holm ?? c.p_permutation)?.toFixed(4) ?? "–"}</td>
                        <td className="num">{(c.p_runs_holm ?? c.p_runs)?.toFixed(4) ?? "needs 2 seeds"}</td>
                        <td className="whitespace-nowrap">
                          {c.significant === undefined ? (
                            "not decided"
                          ) : (
                            <>
                              <Mark kind={c.significant ? "good" : "off"} />
                              {c.significant ? "yes" : "no"}
                            </>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Scroll>
              <p className="mt-3 text-[13px] text-ink-2">
                A difference counts as significant only if both tests agree after correcting for several comparisons. Read from {file}.
              </p>
            </Panel>
            <Panel title="Final success by arm" note={`Held-out tasks, ${level}.`}>
              <Intervals
                zero={false}
                show={(x) => percent(x)}
                rows={r.arms.flatMap((a) =>
                  a.P_final === null ? [] : [{ id: a.arm, label: a.arm, ...a.P_final, note: `${a.seeds.length} ${a.seeds.length === 1 ? "seed" : "seeds"}` }],
                )}
              />
              {r.arms.some((a) => a.seeds.length === 1) && (
                <p className="mt-3 text-[13px] text-ink-2">Arms with one seed: the interval leaves out the variation between learning runs.</p>
              )}
              {r.missing_runs.length > 0 && <p className="mt-3">Missing runs: {r.missing_runs.join(", ")}.</p>}
            </Panel>
          </div>
        );
      }}
    </Load>
  );
}
