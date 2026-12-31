"use client";
import Link from "next/link";
import { Heat, Lines, WithTable } from "@/components/charts";
import { Choice, Empty, Facts, Load, PageHead, Panel, Scroll, Status } from "@/components/ui";
import { type Schemas, useApi } from "@/lib/api";
import { count, percent, usd, when, words } from "@/lib/format";
import { useParam } from "@/lib/params";

type Detail = Schemas["PolicyDetail"];
type Episode = Schemas["Episode"];

const ALGORITHM: Record<string, string> = {
  uniform: "uniform random choice (the control)",
  lin_ts: "linear Thompson sampling",
  lin_ucb: "linear upper confidence bound",
  non_contextual_ts: "Thompson sampling without context",
  fixed_arm: "one fixed strategy",
};

export default function LearningLab() {
  const families = useApi<Schemas["PolicyFamily"][]>("/learning-policies");
  const [wanted, choose] = useParam("experiment");
  const at = families.data?.find((f) => f.family === wanted) ?? families.data?.[0];
  return (
    <>
      <PageHead
        title="Learning lab"
        controls={
          at === undefined ? undefined : (
            <Choice
              label="Experiment"
              all={null}
              value={at.family}
              options={(families.data ?? []).map((f) => [f.family, f.family] as const)}
              onChange={choose}
            />
          )
        }
      >
        The policy that decides how the agent should improve next. It learns only from rewards measured by the evaluator.
      </PageHead>
      <Load of={families}>
        {() =>
          at === undefined ? (
            <Panel title="No learning policy yet">
              <Empty title="Strategy choices, rewards and policy updates appear here.">
                Experiments that evolve their agent create one: B3 chooses at random, B4 learns which strategy pays off.
              </Empty>
            </Panel>
          ) : (
            <Family of={at} />
          )
        }
      </Load>
    </>
  );
}

function Family({ of }: { of: Schemas["PolicyFamily"] }) {
  const detail = useApi<Detail>(`/learning-policies/${of.family}`);
  return (
    <Load of={detail}>
      {(d) => (
        <div className="space-y-6">
          <Choices of={d} selector={of.latest.selector} algorithm={of.algorithm} />
          {d.episodes.length > 0 && (
            <>
              <div className="grid gap-6 xl:grid-cols-2">
                <Rewards of={d.episodes} />
                <Cost of={d.episodes} />
              </div>
              <Episodes of={d.episodes} />
            </>
          )}
          <Versions of={d} />
        </div>
      )}
    </Load>
  );
}

function Choices({ of, selector, algorithm }: { of: Detail; selector: Schemas["SelectorConfig"]; algorithm: string }) {
  return (
    <Panel title="Which strategy, and how sure" note={`Chosen by ${ALGORITHM[algorithm] ?? words(algorithm)}. One column per generation.`}>
      {of.episodes.length === 0 ? (
        <Empty title="No choice made yet">The first choice needs a failure pattern from a training batch.</Empty>
      ) : (
        <Heat
          rows={selector.arms ?? []}
          columns={of.episodes.map((e) => ({ id: e.choice_id, title: String(e.generation), chosen: e.arm, values: e.arm_propensities }))}
        />
      )}
    </Panel>
  );
}

function Rewards({ of }: { of: readonly Episode[] }) {
  const max = Math.max(0.05, ...of.map((e) => Math.abs(e.reward ?? 0)));
  return (
    <Panel title="Verified reward" note="Gain on the selection tasks, less cost, regressions and safety violations. From −1 to 1.">
      <ul className="space-y-1.5">
        {of.map((e) => (
          <li key={e.choice_id} className="grid grid-cols-[2.5rem_minmax(0,1fr)_4rem] items-center gap-3">
            <span className="text-ink-2">g{e.generation}</span>
            <span className="relative h-4 before:absolute before:inset-y-[-3px] before:left-1/2 before:border-l before:border-rule-strong">
              {e.reward !== null && (
                <span
                  className={`absolute inset-y-0 ${e.reward < 0 ? "grow-left right-1/2 rounded-l-[4px] bg-[var(--s8)]" : "grow-right left-1/2 rounded-r-[4px] bg-[var(--s1)]"}`}
                  style={{ width: `${(50 * Math.abs(e.reward)) / max}%`, minWidth: 2 }}
                />
              )}
            </span>
            <span className="text-right tabular-nums">{e.reward === null ? "none" : e.reward.toFixed(2).replace("-", "−")}</span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-[13px] text-ink-2">&ldquo;None&rdquo; means no candidate was evaluated, so there is nothing to learn from.</p>
    </Panel>
  );
}

function Cost({ of }: { of: readonly Episode[] }) {
  const points = of.reduce<{ x: number; y: number }[]>((all, e) => [...all, { x: e.generation, y: (all.at(-1)?.y ?? 0) + (e.cost_usd ?? 0) }], []);
  return (
    <Panel title="Cost of trying changes" note="Running total: proposing candidates and evaluating them.">
      <WithTable
        chart={
          <Lines
            series={[{ id: "total", name: "total", color: "var(--s1)", points }]}
            xLabel="generation"
            yLabel="US dollars"
            showX={String}
            showY={usd}
          />
        }
        table={
          <table className="table">
            <thead>
              <tr>
                <th>Generation</th>
                <th className="num">This generation</th>
                <th className="num">Total</th>
              </tr>
            </thead>
            <tbody>
              {of.map((e, i) => (
                <tr key={e.choice_id}>
                  <td>{e.generation}</td>
                  <td className="num">{usd(e.cost_usd)}</td>
                  <td className="num">{usd(points[i]?.y)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        }
      />
    </Panel>
  );
}

function Episodes({ of }: { of: readonly Episode[] }) {
  const [wanted, choose] = useParam("choice");
  const at = of.find((e) => e.choice_id === wanted) ?? of.at(-1);
  if (at === undefined) return null;
  const c = at.reward_components;
  return (
    <Panel
      title={`Generation ${at.generation} in detail`}
      actions={
        <Choice
          label="Generation"
          all={null}
          value={at.choice_id}
          options={of.map((e) => [e.choice_id, `${e.generation}: ${words(e.arm)}`] as const)}
          onChange={choose}
        />
      }
    >
      <div className="grid gap-8 lg:grid-cols-2 xl:grid-cols-3">
        <div className="space-y-5">
          <Facts
            rows={[
              ["Strategy", words(at.arm)],
              ["Chance", percent(at.propensity, 1)],
              ["Policy version", String(at.policy_version)],
              ["Decided", when(at.created_at)],
              ["Cost", usd(at.cost_usd)],
            ]}
          />
          <div>
            <h3 className="mb-1">Candidates</h3>
            {at.candidates.length === 0 && <p className="text-ink-2">No usable proposal.</p>}
            <ul className="space-y-2">
              {at.candidates.map((x) => (
                <li key={x.candidate_id}>
                  <Link className="underline" href={`/approvals?candidate=${x.candidate_id}`}>
                    {x.description}
                  </Link>
                  <span className="block">
                    <Status of={x.status} />
                  </span>
                </li>
              ))}
            </ul>
          </div>
        </div>
        <div>
          <h3 className="mb-1">What the policy saw</h3>
          <table className="table">
            <tbody>
              {at.context.names.map((name, i) => (
                <tr key={name}>
                  <td>{words(name).replace(".", ": ")}</td>
                  <td className="num">{(at.context.values[i] ?? 0).toFixed(3).replace("-", "−")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div>
          <h3 className="mb-1">How the reward adds up</h3>
          {c === null ? (
            <p className="text-ink-2">No reward was issued.</p>
          ) : (
            <table className="table">
              <tbody>
                {(
                  [
                    ["gain on selection", c.delta_p],
                    ["cost term", c.cost_term],
                    ["regression term", c.regression_term],
                    ["safety term", c.safety_term],
                    ["sum", c.raw],
                    ["reward, limited to −1…1", c.clipped],
                  ] as const
                ).map(([name, value]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td className="num">{value.toFixed(3).replace("-", "−")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </Panel>
  );
}

function Versions({ of }: { of: Detail }) {
  return (
    <Panel title="Policy updates" note={`${count(of.versions.length)} versions. Each update applies one verified reward; earlier versions can be restored.`}>
      <Scroll label="Policy versions">
        <table className="table">
          <thead>
            <tr>
              <th className="num">Version</th>
              <th>Change</th>
              <th>Reward applied</th>
              <th>By</th>
              <th>Time</th>
            </tr>
          </thead>
          <tbody>
            {of.versions.map(({ record: r, actor, created_at }) => (
              <tr key={r.policy_id}>
                <td className="num">{r.version}</td>
                <td>
                  {words(r.kind ?? "initial")}
                  {r.reason != null && <span className="block text-ink-2">{r.reason}</span>}
                </td>
                <td className="font-mono text-[12.5px]">{r.reward_id?.slice(-8) ?? "–"}</td>
                <td>{actor}</td>
                <td className="whitespace-nowrap">{when(created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </Panel>
  );
}
