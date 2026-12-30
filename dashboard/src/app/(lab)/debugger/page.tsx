"use client";
import { Choice, Empty, Load, Mark, More, PageHead, Panel, Passed, RunLink, Scroll, Status } from "@/components/ui";
import { query, type Schemas, type Trajectory, useApi, usePages } from "@/lib/api";
import { experimentOptions, OUTCOMES, PURPOSE_TEXT, PURPOSES } from "@/lib/domain";
import { compact, duration, usd, when } from "@/lib/format";
import { useLive } from "@/lib/live";
import { useParam } from "@/lib/params";

const QUIET = 15 * 60 * 1000;

export default function Debugger() {
  const [experiment, setExperiment] = useParam("experiment");
  const [purpose, setPurpose] = useParam("purpose");
  const [outcome, setOutcome] = useParam("outcome");
  const [running, setRunning] = useParam("running");
  const experiments = useApi<Schemas["ExperimentOut"][]>("/experiments");
  const runs = usePages<Trajectory>(`/trajectories${query({ experiment_id: experiment, purpose, outcome, running, limit: 50 })}`);
  const { state } = useLive();
  return (
    <>
      <PageHead
        title="Execution"
        controls={
          <>
            <Choice label="Experiment" value={experiment} options={experimentOptions(experiments.data)} onChange={setExperiment} />
            <Choice label="Purpose" value={purpose} options={PURPOSES.map((p) => [p, PURPOSE_TEXT[p] ?? p] as const)} onChange={setPurpose} />
            <Choice label="How it ended" value={outcome} options={OUTCOMES} onChange={setOutcome} />
            <Choice
              label="State"
              value={running}
              options={[
                ["true", "in progress"],
                ["false", "ended"],
              ]}
              onChange={setRunning}
            />
          </>
        }
      >
        Every stored run of an agent on a task. Open one to follow its tool calls step by step.
      </PageHead>
      <Panel title="Runs" note="Newest first.">
        {(state?.withheld_running ?? 0) > 0 && (
          <p className="mb-3">
            <Mark kind="running" />
            {state?.withheld_running} test runs in progress are not listed. They are withheld until their study is complete.
          </p>
        )}
        <Load of={runs}>
          {(rows) =>
            rows.length === 0 ? (
              <Empty title="No run matches">Change the filters, or start a run with evoloop run-task --db.</Empty>
            ) : (
              <>
                <Scroll label="Runs">
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Task</th>
                        <th>Purpose</th>
                        <th>How it ended</th>
                        <th>Hidden tests</th>
                        <th className="num">Events</th>
                        <th className="num">Tokens</th>
                        <th className="num">Cost</th>
                        <th className="num">Time</th>
                        <th>Started</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((t) => (
                        <tr key={t.trajectory_id}>
                          <td>
                            <RunLink id={t.trajectory_id}>{t.task_id}</RunLink>
                          </td>
                          <td className="whitespace-nowrap">{PURPOSE_TEXT[t.purpose]}</td>
                          <td>{t.outcome === null ? <InProgress of={t} /> : <Status of={t.outcome} />}</td>
                          <td>
                            <Passed of={t.passed} />
                          </td>
                          <td className="num">{t.events}</td>
                          <td className="num">{compact((t.usage.prompt_tokens ?? 0) + (t.usage.completion_tokens ?? 0))}</td>
                          <td className="num">{usd(t.cost_usd)}</td>
                          <td className="num">{duration(t.wall_ms)}</td>
                          <td className="whitespace-nowrap">{when(t.started_at)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Scroll>
                <More of={runs} />
              </>
            )
          }
        </Load>
      </Panel>
    </>
  );
}

function InProgress({ of }: { of: Trajectory }) {
  const last = Date.parse(of.last_event_at ?? of.started_at);
  const { state } = useLive();
  // the newest event anywhere stands in for "now": rendering stays pure, and a stopped system shows no false activity
  const now = Math.max(last, ...(state?.running ?? []).map((r) => Date.parse(r.last_event_at ?? r.started_at)));
  return now - last > QUIET ? (
    <span>
      <Mark kind="warning" />
      interrupted
    </span>
  ) : (
    <span>
      <Mark kind="running" />
      in progress
    </span>
  );
}
