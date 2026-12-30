"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { Empty, Facts, Hash, Load, Mark, PageHead, Panel, Passed, RunLink, Scroll, Status } from "@/components/ui";
import { type Schemas, useApi } from "@/lib/api";
import { armText } from "@/lib/domain";
import { count, duration, percent, points, usd, when, words } from "@/lib/format";

type Detail = Schemas["ExperimentDetail"];
type Checkpoint = Schemas["CheckpointOut"];

export default function ExperimentView() {
  const id = decodeURIComponent(useParams<{ id: string }>().id);
  const detail = useApi<Detail>(`/experiments/${id}`);
  const results = useApi<Schemas["ExperimentResults"]>(`/experiments/${id}/results`);
  return (
    <>
      <p className="mb-2 text-[13px]">
        <Link className="underline" href="/experiments">
          Experiments
        </Link>
      </p>
      <PageHead title={id}>
        {detail.data?.summary.arm == null
          ? "Runs from before the experiment manager existed."
          : `${detail.data.summary.arm}: ${armText(detail.data.summary.arm)}, seed ${detail.data.summary.seed}, study ${detail.data.summary.study}.`}
      </PageHead>
      <Load of={detail}>
        {(d) => (
          <div className="space-y-6">
            {d.waiting_for_approval.length > 0 && (
              <Panel title="Stopped: a change needs your decision">
                <p>
                  <Mark kind="warning" />
                  The experiment continues only after someone approves or denies{" "}
                  <Link className="underline" href={`/approvals?candidate=${d.waiting_for_approval[0]}`}>
                    this high-risk change
                  </Link>
                  .
                </p>
              </Panel>
            )}
            <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
              <Setup of={d} />
              <Panel title="Results on held-out tasks">
                <Load of={results}>
                  {(r) =>
                    r.checkpoints.length === 0 ? (
                      <Empty title="No results to show">{r.withheld ?? "No checkpoint is measured yet."}</Empty>
                    ) : (
                      <Matrix of={r.checkpoints} />
                    )
                  }
                </Load>
              </Panel>
            </div>
            {results.data !== null && results.data.checkpoints.length > 0 && <Measures of={results.data} />}
            <div className="grid items-start gap-6 xl:grid-cols-2">
              <History of={d.promotions} />
              <Journal of={d.steps} />
            </div>
          </div>
        )}
      </Load>
    </>
  );
}

function Setup({ of }: { of: Detail }) {
  const { summary: s, config: c, environment: env } = of;
  return (
    <Panel title="Setup">
      <Facts
        rows={[
          ["State", s.completed ? "complete" : s.recorded ? `not complete, last step ${s.last_step}` : "trajectories only"],
          ["Started", when(s.created_at)],
          [
            "Runs",
            <Link key="r" className="underline" href={`/debugger?experiment=${s.experiment_id}`}>
              {count(s.runs)} stored, {usd(s.runs_usd)}
            </Link>,
          ],
          ...(c === null
            ? []
            : ([
                ["Generations", `${s.generation ?? 0} of ${c.schedule.generations}, ${c.schedule.train_batch} training tasks each`],
                ["Learning budget", `${usd(s.learning_usd)} used of ${usd(c.budget.learning_usd)}`],
                ["Benchmark", `${c.benchmark.name} ${c.benchmark.version}`],
                ["Limits per run", `${c.limits.max_steps} steps, ${count(c.limits.max_tokens)} tokens, ${usd(c.limits.max_usd)}`],
                ["Initial agent", <Hash key="h" of={c.initial_agent_version} />],
              ] as const)),
          ...(env === null
            ? []
            : ([
                ["Models", [...new Set(Object.values(env.model_ids))].join(", ")],
                ["Code", <span key="c" className="font-mono text-[12.5px]">{env.code_commit.slice(0, 10)}</span>],
              ] as const)),
        ]}
      />
    </Panel>
  );
}

function Matrix({ of }: { of: Checkpoint[] }) {
  const tasks = [...new Set(of.flatMap((c) => c.evaluations.map((e) => e.task_id)))].sort();
  return (
    <Scroll label="Result of every test task at every checkpoint">
      <table className="table">
        <thead>
          <tr>
            <th>Task</th>
            {of.map((c) => (
              <th key={c.generation}>Generation {c.generation}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tasks.map((t) => (
            <tr key={t}>
              <td>{t}</td>
              {of.map((c) => (
                <td key={c.generation}>
                  {c.evaluations
                    .filter((e) => e.task_id === t)
                    .map((e) => (
                      <RunLink key={e.trajectory_id} id={e.trajectory_id}>
                        {e.attribution === "environment" ? "not graded" : <Passed of={e.passed} />}
                      </RunLink>
                    ))}
                </td>
              ))}
            </tr>
          ))}
          <tr>
            <td className="font-semibold">Solved</td>
            {of.map((c) => (
              <td key={c.generation} className="font-semibold">
                {percent(c.success.value)}
                {c.reused_from !== null && <span className="block text-[13px] font-normal text-ink-2">same agent as generation {c.reused_from}</span>}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
    </Scroll>
  );
}

function Measures({ of }: { of: Schemas["ExperimentResults"] }) {
  return (
    <Panel title="Cost and latency" note="Learning cost adds up over generations. Test runs are measurement and are not part of it.">
      <Scroll label="Cost and latency by checkpoint">
        <table className="table">
          <thead>
            <tr>
              <th className="num">Generation</th>
              <th>Agent</th>
              <th className="num">Learning cost so far</th>
              <th className="num">Points gained per US dollar in it</th>
              <th className="num">Cost of the test</th>
              <th className="num">Mean cost per run</th>
              <th className="num">Mean time per run</th>
            </tr>
          </thead>
          <tbody>
            {of.checkpoints.map((c, i) => {
              const le = of.learning_efficiency[i - 1];
              return (
                <tr key={c.generation}>
                  <td className="num">{c.generation}</td>
                  <td>
                    <Hash of={c.agent_version_hash} />
                  </td>
                  <td className="num">{usd(c.learning_usd)}</td>
                  <td className="num" title={le?.reason ?? undefined}>
                    {le?.value == null ? "–" : (100 * le.value).toFixed(1).replace("-", "−")}
                  </td>
                  <td className="num">{usd(c.test_usd)}</td>
                  <td className="num">{usd(c.mean_run_usd)}</td>
                  <td className="num">{duration(c.mean_run_ms)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Scroll>
      {of.comparisons.length > 0 && (
        <>
          <h3 className="mt-6 mb-1">Candidates against their parents</h3>
          <Scroll label="Selection comparisons">
            <table className="table">
              <thead>
                <tr>
                  <th>Candidate</th>
                  <th>Stage</th>
                  <th className="num">Tasks</th>
                  <th className="num">Parent</th>
                  <th className="num">Child</th>
                  <th className="num">Difference</th>
                  <th className="num">Interval</th>
                  <th className="num">Regressions</th>
                  <th>Decision</th>
                </tr>
              </thead>
              <tbody>
                {of.comparisons.map((c) => (
                  <tr key={c.comparison_id}>
                    <td>
                      <Link className="font-mono text-[12.5px] underline" href={`/approvals?candidate=${c.candidate_id}`}>
                        {c.candidate_id.slice(-8)}
                      </Link>
                    </td>
                    <td>{c.stage}</td>
                    <td className="num">{c.n_tasks}</td>
                    <td className="num">{percent(c.parent_success)}</td>
                    <td className="num">{percent(c.child_success)}</td>
                    <td className="num">{points(c.paired_diff)}</td>
                    <td className="num">
                      {points(c.ci_low)} to {points(c.ci_high)}
                    </td>
                    <td className="num">{percent(c.regression_rate)}</td>
                    <td>
                      <Status of={c.decision} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
        </>
      )}
    </Panel>
  );
}

function History({ of }: { of: Schemas["PromotionOut"][] }) {
  return (
    <Panel title="Active agent over time" note="Every move of the active version, and every refusal, with its reason.">
      {of.length === 0 ? (
        <Empty title="The agent never changed" />
      ) : (
        <ol className="space-y-3">
          {of.map((p) => (
            <li key={p.promotion_id}>
              <p>
                <span className="font-medium">{words(p.kind)}</span> <Hash of={p.to_version_hash} />{" "}
                <span className="text-[13px] text-ink-2">
                  {when(p.created_at)}, {p.actor}
                </span>
              </p>
              <p className="max-w-[70ch] text-ink-2">{p.reason}</p>
            </li>
          ))}
        </ol>
      )}
    </Panel>
  );
}

function Journal({ of }: { of: Schemas["StepOut"][] }) {
  return (
    <Panel title="Journal" note="Finished steps, newest first. An interrupted experiment resumes after the last one.">
      {of.length === 0 ? (
        <Empty title="No journal for these runs" />
      ) : (
        <ol className="max-h-[420px] overflow-y-auto" tabIndex={0} aria-label="Finished steps">
          {of.toReversed().map((s) => (
            <li key={s.seq} className="fresh flex justify-between gap-4 border-b border-rule py-1">
              <span className="font-mono text-[12.5px]">{s.key}</span>
              <span className="shrink-0 text-[13px] text-ink-2">{when(s.at)}</span>
            </li>
          ))}
        </ol>
      )}
    </Panel>
  );
}
