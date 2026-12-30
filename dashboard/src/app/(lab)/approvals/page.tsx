"use client";
import { type FormEvent, useState } from "react";
import { Changes, Empty, Facts, Hash, Load, Mark, More, PageHead, Panel, Passed, RunLink, Scroll, Status } from "@/components/ui";
import { ApiProblem, request, type Schemas, useApi, usePages } from "@/lib/api";
import { percent, points, usd, when, words } from "@/lib/format";
import { useParam } from "@/lib/params";

type Detail = Schemas["CandidateDetail"];
type Row = Schemas["CandidateOut"];

export default function Approvals() {
  const [wanted, select] = useParam("candidate");
  const pending = usePages<Row>("/evolution/candidates?approval_state=pending");
  const all = usePages<Row>("/evolution/candidates?limit=50");
  const reload = () => {
    pending.reload();
    all.reload();
  };
  const at = wanted !== "" ? wanted : (pending.data?.[0]?.candidate.candidate_id ?? "");
  return (
    <>
      <PageHead title="Approvals">
        High-risk changes wait here for a person. Approving one only lets it be evaluated; the measured result still decides whether it is used.
      </PageHead>
      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <div className="space-y-6">
          <Panel title="Waiting for a decision">
            <Load of={pending}>
              {(rows) =>
                rows.length === 0 ? (
                  <Empty title="Nothing is waiting">
                    A change to what the agent may run or touch is classified as high risk and stops its experiment until someone decides.
                  </Empty>
                ) : (
                  <List rows={rows} at={at} select={select} />
                )
              }
            </Load>
          </Panel>
          <Panel title="All candidates" note="Newest first, including rejected and invalid ones.">
            <Load of={all}>
              {(rows) =>
                rows.length === 0 ? (
                  <Empty title="No change has been proposed yet">Experiments with evolution (B3, B4 and the ablations) propose them.</Empty>
                ) : (
                  <>
                    <List rows={rows} at={at} select={select} />
                    <More of={all} />
                  </>
                )
              }
            </Load>
          </Panel>
        </div>
        {at === "" ? null : <Candidate key={at} id={at} changed={reload} />}
      </div>
    </>
  );
}

function List({ rows, at, select }: { rows: Row[]; at: string; select: (id: string) => void }) {
  return (
    <ul className="divide-y divide-rule">
      {rows.map(({ candidate: c, experiment_id, created_at }) => (
        <li key={c.candidate_id}>
          <button
            type="button"
            aria-pressed={at === c.candidate_id}
            onClick={() => select(c.candidate_id)}
            className="block w-full px-2 py-2 text-left hover:bg-sunk aria-pressed:bg-sunk"
          >
            <span className="flex flex-wrap justify-between gap-x-4">
              <span className="font-medium">{words(c.strategy)}</span>
              <Status of={c.status ?? "proposed"} />
            </span>
            <span className="line-clamp-2">{c.modification_description}</span>
            <span className="block text-[13px] text-ink-2">
              {experiment_id ?? "no experiment"}, {when(created_at)}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

function Candidate({ id, changed }: { id: string; changed: () => void }) {
  const detail = useApi<Detail>(`/evolution/candidates/${id}`);
  return (
    <Load of={detail}>
      {(d) => {
        const { candidate: c, ...row } = d.summary;
        return (
          <div className="space-y-6">
            <Panel title={c.modification_description} note={`Strategy: ${words(c.strategy)}. Aimed at failures of the kind "${words(c.target_failure_category)}".`}>
              <Facts
                rows={[
                  ["Status", <Status key="s" of={c.status ?? "proposed"} />],
                  ["Risk", `${c.risk_level}, classified by fixed rules`],
                  ["Approval", <Approval key="a" of={d.summary} />],
                  ["Expected benefit", <span key="b">{c.expected_benefit} <span className="text-ink-2">(the proposer&rsquo;s claim, not evidence)</span></span>],
                  ["Known risks", (c.regression_risks ?? []).join("; ") || "none named"],
                  ["Parent", <Hash key="p" of={c.parent_version_hash} />],
                  ["Proposed", `${when(row.created_at)}, generation ${row.generation ?? "–"}, ${usd(c.generation_cost_usd)}`],
                  ...(c.invalid_reason == null ? [] : ([["Refused because", c.invalid_reason]] as const)),
                ]}
              />
            </Panel>
            {c.approval_state === "pending" && (
              <Decide
                id={id}
                experiment={row.experiment_id}
                done={() => {
                  detail.reload();
                  changed();
                }}
              />
            )}
            <Panel title="What it changes" note={c.child_version_hash == null ? "This patch was refused. It is shown as proposed." : "Compared with its parent."}>
              {c.child_version_hash == null ? <pre className="code bg-sunk px-3 py-2">{JSON.stringify(c.patch, null, 2)}</pre> : <Changes of={d.changes} />}
            </Panel>
            <Evidence of={d} />
          </div>
        );
      }}
    </Load>
  );
}

function Approval({ of }: { of: Row }) {
  const state = of.candidate.approval_state ?? "not_required";
  if (state === "not_required") return "not needed at this risk";
  return (
    <>
      <Status of={state} />
      {of.approval_note !== null && <span className="text-ink-2">: {of.approval_note}</span>}
    </>
  );
}

function Decide({ id, experiment, done }: { id: string; experiment: string | null; done: () => void }) {
  const session = useApi<Schemas["Session"]>("/session");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const decide = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const button = (event.nativeEvent as SubmitEvent).submitter as HTMLButtonElement | null;
    setBusy(true);
    setError(null);
    try {
      await request(`/evolution/candidates/${id}/decision`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ approve: button?.value === "approve", note }),
      });
    } catch (e) {
      setError(e instanceof ApiProblem ? e.message : "The decision was not recorded.");
    }
    setBusy(false);
    done();
  };
  const able = session.data?.approvals === true;
  return (
    <Panel title="Your decision" note="It is final and is recorded with your reason.">
      <form onSubmit={decide}>
        <label htmlFor="note" className="block text-[13px] text-ink-2">
          Reason
        </label>
        <textarea id="note" required maxLength={2000} rows={3} className="field mt-1 h-auto w-full py-2" value={note} onChange={(e) => setNote(e.target.value)} />
        <div className="mt-3 flex flex-wrap gap-3">
          <button type="submit" name="decision" value="approve" className="btn btn-solid" disabled={busy || !able || note.trim() === ""}>
            Approve for evaluation
          </button>
          <button type="submit" name="decision" value="deny" className="btn" disabled={busy || !able || note.trim() === ""}>
            Deny
          </button>
        </div>
        {error !== null && (
          <p role="alert" className="mt-3">
            <Mark kind="critical" />
            {error}
          </p>
        )}
        {session.data !== null && !able && <p className="mt-3">This API server has no operator login, so it cannot record decisions.</p>}
        <p className="mt-3 text-[13px] text-ink-2">
          {experiment === null ? "" : `Then run the command of ${experiment} again; it continues where it stopped.`}
        </p>
      </form>
    </Panel>
  );
}

function Evidence({ of }: { of: Detail }) {
  const rows = of.summary.comparisons;
  if (rows.length === 0)
    return (
      <Panel title="Measured result">
        <Empty title="Not evaluated">A candidate is judged against its parent on selection tasks: a quick screen first, then a confirmation.</Empty>
      </Panel>
    );
  const stage = of.grades.some((g) => g.stage === "confirm") ? "confirm" : "screen";
  const side = (role: string) => of.grades.find((g) => g.stage === stage && g.role === role)?.evaluations ?? [];
  const child = side("child");
  return (
    <Panel title="Measured result" note="Parent and child ran the same selection tasks with the same seeds.">
      <Scroll label="Comparisons">
        <table className="table">
          <thead>
            <tr>
              <th>Stage</th>
              <th className="num">Parent</th>
              <th className="num">Child</th>
              <th className="num">Difference</th>
              <th className="num">Interval</th>
              <th className="num">Regressions</th>
              <th>Decision</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.comparison_id}>
                <td>{c.stage}</td>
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
      {of.promotions.map((p) => (
        <p key={p.promotion_id} className="mt-3 max-w-[75ch]">
          {p.reason}
        </p>
      ))}
      <h3 className="mt-5 mb-1">Task by task, {stage === "confirm" ? "confirmation" : "screen"}</h3>
      <Scroll label="Paired runs">
        <table className="table">
          <thead>
            <tr>
              <th>Task</th>
              <th>Parent</th>
              <th>Child</th>
            </tr>
          </thead>
          <tbody>
            {side("parent").map((p) => {
              const other = child.find((e) => e.task_id === p.task_id && e.repeat_idx === p.repeat_idx);
              return (
                <tr key={p.trajectory_id}>
                  <td>
                    {p.task_id}
                    {p.repeat_idx > 0 && <span className="text-ink-2"> repeat {p.repeat_idx}</span>}
                  </td>
                  {[p, other].map((e, i) => (
                    <td key={i}>
                      {e === undefined ? (
                        "–"
                      ) : (
                        <RunLink id={e.trajectory_id}>
                          <Passed of={e.passed} />
                        </RunLink>
                      )}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </Scroll>
    </Panel>
  );
}
