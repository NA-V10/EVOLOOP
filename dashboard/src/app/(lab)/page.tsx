"use client";
import Link from "next/link";
import { Bars, Lines, WithTable } from "@/components/charts";
import { Choice, Empty, Figure, Figures, Load, MetricFigure, PageHead, Panel, Scroll, Status } from "@/components/ui";
import { query, type Schemas, useApi, usePages } from "@/lib/api";
import { armColor, armText, PURPOSE_TEXT, PURPOSES } from "@/lib/domain";
import { compact, count, percent, points, usd, when, words } from "@/lib/format";
import { useParam } from "@/lib/params";

type Summary = Schemas["ExperimentMetrics"];

export default function Evolution() {
  const metrics = useApi<Schemas["MetricsOut"]>("/metrics");
  const [wanted, choose] = useParam("experiment");
  const all = metrics.data?.experiments ?? [];
  const shown = all.find((m) => m.experiment.experiment_id === wanted) ?? all[0];
  return (
    <>
      <PageHead
        title="Evolution"
        controls={
          shown === undefined ? undefined : (
            <Choice
              label="Experiment"
              all={null}
              value={shown.experiment.experiment_id}
              options={all.map((m) => [m.experiment.experiment_id, m.experiment.experiment_id] as const)}
              onChange={choose}
            />
          )
        }
      >
        How one agent changed over its generations, what that gained on held-out tasks, and what it cost.
      </PageHead>
      <Load of={metrics}>
        {(data) => (
          <div className="space-y-6">
            {shown === undefined ? (
              <Panel title="No experiment has run yet">
                <Empty
                  title="Generations, success and learning efficiency appear here once an experiment runs."
                  command={
                    "evoloop experiment plan --name NAME --config CONFIG.yaml --split SPLIT.yaml --out study.yaml\nevoloop experiment run --study study.yaml --config CONFIG.yaml --split SPLIT.yaml"
                  }
                >
                  Commit the study plan between the two commands. The records below come from earlier pilot runs.
                </Empty>
              </Panel>
            ) : (
              <Experiment of={shown} />
            )}
            <Records of={data.totals} />
          </div>
        )}
      </Load>
    </>
  );
}

function Experiment({ of }: { of: Summary }) {
  const e = of.experiment;
  const n = (s: Schemas["CandidateStatus"]) => of.candidates[s] ?? 0;
  const open = n("proposed") + n("awaiting_approval") + n("screening") + n("confirming");
  const gain =
    of.success?.value != null && of.initial_success?.value != null
      ? `${points(of.success.value - of.initial_success.value)} since generation 0`
      : null;
  return (
    <>
      <Panel
        title={e.arm === null ? "Experiment" : `${e.arm}: ${armText(e.arm)}`}
        note={
          <>
            {e.experiment_id}. {e.completed ? "Complete" : `Not complete, last step ${when(e.last_step_at)}`}.{" "}
            <Link className="underline" href={`/experiments/${e.experiment_id}`}>
              Open the experiment
            </Link>
          </>
        }
      >
        <Figures>
          <Figure label="Generation" value={`${e.generation ?? 0} of ${e.generations ?? "?"}`} />
          {e.withheld ? (
            <Figure label="Held-out success" value="Withheld" note="until every run of the study is complete" />
          ) : (
            <MetricFigure label="Held-out success" of={of.success} show={percent} note={gain} />
          )}
          <MetricFigure
            label="Learning efficiency"
            of={of.learning_efficiency}
            show={(x) => `${(100 * x).toFixed(1)}`}
            note="points gained per US dollar"
          />
          <Figure label="Learning cost" value={usd(e.learning_usd)} note={`${count(e.runs)} runs stored`} />
          <Figure
            label="Candidates accepted"
            value={count(n("promoted"))}
            note={`${n("rejected")} rejected, ${n("invalid")} invalid${open > 0 ? `, ${open} open` : ""}`}
          />
          <MetricFigure label="Regression rate" of={of.regression_rate} show={(x) => percent(x, 1)} note="of accepted candidates" />
        </Figures>
      </Panel>
      <div className="grid gap-6 xl:grid-cols-2">
        <Curve id={e.experiment_id} arm={e.arm} />
        <Decisions id={e.experiment_id} />
      </div>
    </>
  );
}

function Curve({ id, arm }: { id: string; arm: string | null }) {
  const results = useApi<Schemas["ExperimentResults"]>(`/experiments/${id}/results`);
  return (
    <Panel title="Success on held-out tasks" note="Share of test tasks solved at each checkpoint planned in advance.">
      <Load of={results}>
        {(r) => {
          const known = r.checkpoints.filter((c) => c.success.value !== null);
          if (known.length === 0) return <Empty title="No results to show">{r.withheld ?? "No checkpoint is measured yet."}</Empty>;
          return (
            <WithTable
              chart={
                <Lines
                  series={[
                    {
                      id,
                      name: arm ?? id,
                      color: armColor(arm),
                      points: known.map((c) => ({ x: c.generation, y: c.success.value ?? 0 })),
                    },
                  ]}
                  max={1}
                  xLabel="generation"
                  yLabel="tasks solved"
                  showX={String}
                  showY={percent}
                />
              }
              table={
                <table className="table">
                  <thead>
                    <tr>
                      <th>Generation</th>
                      <th className="num">Success</th>
                      <th className="num">Learning cost so far</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.checkpoints.map((c) => (
                      <tr key={c.generation}>
                        <td>{c.generation}</td>
                        <td className="num">{percent(c.success.value, 1)}</td>
                        <td className="num">{usd(c.learning_usd)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              }
            />
          );
        }}
      </Load>
    </Panel>
  );
}

function Decisions({ id }: { id: string }) {
  const found = usePages<Schemas["CandidateOut"]>(`/evolution/candidates${query({ experiment_id: id, limit: 12 })}`);
  return (
    <Panel title="Latest changes tried" note="Every candidate is judged against its parent on the same tasks.">
      <Load of={found}>
        {(rows) =>
          rows.length === 0 ? (
            <Empty title="No candidate yet">Only the arms with evolution (B3, B4 and the ablations) change their agent.</Empty>
          ) : (
            <Scroll label="Candidates">
              <table className="table">
                <thead>
                  <tr>
                    <th className="num">Gen.</th>
                    <th>Strategy</th>
                    <th className="num">Gain on selection</th>
                    <th>Decision</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((c) => (
                    <tr key={c.candidate.candidate_id}>
                      <td className="num">{c.generation ?? "–"}</td>
                      <td>
                        <Link className="underline" href={`/approvals?candidate=${c.candidate.candidate_id}`}>
                          {words(c.candidate.strategy)}
                        </Link>
                      </td>
                      <td className="num">{points(c.comparisons.at(-1)?.paired_diff)}</td>
                      <td>
                        <Status of={c.candidate.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
          )
        }
      </Load>
    </Panel>
  );
}

function Records({ of }: { of: Schemas["Totals"] }) {
  const sum = (x: Record<string, number | undefined>) => Object.values(x).reduce<number>((a, b) => a + (b ?? 0), 0);
  const runs = PURPOSES.map((p) => ({ id: p, label: PURPOSE_TEXT[p] ?? p, value: of.trajectories[p] ?? 0 })).filter((b) => b.value > 0);
  const parts = (x: Record<string, number | undefined>) =>
    Object.entries(x)
      .map(([k, n]) => `${n} ${words(k)}`)
      .join(", ") || "none yet";
  return (
    <Panel title="Everything recorded" note="All stored records, from every experiment and pilot.">
      <div className="grid gap-x-12 gap-y-6 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <div>
          <h3 className="mb-3">Agent runs by purpose</h3>
          {runs.length === 0 ? <Empty title="No runs stored" /> : <Bars rows={runs} show={compact} />}
        </div>
        <dl className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-4">
          <Figure label="Cost of all runs" value={usd(of.runs_usd)} />
          <Figure label="Experiences" value={count(sum(of.experiences))} note={parts(of.experiences)} />
          <Figure label="Memory items" value={count(sum(of.memory_items))} note={parts(of.memory_items)} />
          <Figure label="Skills" value={count(sum(of.skills))} note={parts(of.skills)} />
        </dl>
      </div>
    </Panel>
  );
}
