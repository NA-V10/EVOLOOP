"use client";
import Link from "next/link";
import { useMemo } from "react";
import { Changes, Choice, Empty, Facts, Load, PageHead, Panel, Status } from "@/components/ui";
import { query, type Schemas, useApi } from "@/lib/api";
import { experimentOptions } from "@/lib/domain";
import { percent, points, shortHash, when, words } from "@/lib/format";
import { layered } from "@/lib/graph";
import { useParam } from "@/lib/params";

type Node = Schemas["LineageNode"];
const [W, H, GX, GY] = [176, 58, 56, 20];

export default function LineageView() {
  const [experiment, setExperiment] = useParam("experiment");
  const [selected, select] = useParam("version");
  const experiments = useApi<Schemas["ExperimentOut"][]>("/experiments");
  const graph = useApi<Schemas["Lineage"]>(`/evolution/lineage${query({ experiment_id: experiment })}`);
  return (
    <>
      <PageHead
        title="Agent lineage"
        controls={
          <Choice
            label="Experiment"
            value={experiment}
            options={experimentOptions(experiments.data)}
            onChange={(e) => {
              select("");
              setExperiment(e);
            }}
          />
        }
      >
        Every version of the agent, what it was changed from, and how it was judged. Rejected branches stay in the archive.
      </PageHead>
      <div className="space-y-6">
        <Panel title="Versions" note="Each step to the right is one change. Select a version to see what changed.">
          <Load of={graph}>
            {(g) =>
              g.nodes.length === 0 ? (
                <Empty title="No agent version is registered">The first run stores the initial agent here.</Empty>
              ) : (
                <Tree of={g} selected={selected} select={select} />
              )
            }
          </Load>
        </Panel>
        {selected !== "" && (
          <Version hash={selected} node={graph.data?.nodes.find((n) => n.version_hash === selected)} select={select} />
        )}
        {graph.data !== null && graph.data.archived.length > 0 && (
          <Panel title="Refused patches" note="Proposals that never became a version, kept with the reason.">
            <ul className="space-y-3">
              {graph.data.archived.map((c) => (
                <li key={c.candidate.candidate_id}>
                  <Status of={c.candidate.status} /> <span className="font-medium">{words(c.candidate.strategy)}</span>:{" "}
                  {c.candidate.modification_description}
                  <p className="text-ink-2">{c.candidate.invalid_reason}</p>
                </li>
              ))}
            </ul>
          </Panel>
        )}
      </div>
    </>
  );
}

function title(n: Node): string {
  if (n.strategy !== null) return words(n.strategy);
  return { seed: "initial agent", manual: "initial agent", overlay: n.generation > 0 ? "skills added" : "setup or skill trial", rollback: "rollback" }[n.origin] ?? words(n.origin);
}

function Tree({ of, selected, select }: { of: Schemas["Lineage"]; selected: string; select: (h: string) => void }) {
  const placed = useMemo(
    () =>
      new Map(
        layered(
          of.nodes.map((n) => n.version_hash),
          of.edges,
        ).map((p) => [p.id, p]),
      ),
    [of],
  );
  const x = (h: string) => 2 + (placed.get(h)?.column ?? 0) * (W + GX);
  const y = (h: string) => 2 + (placed.get(h)?.row ?? 0) * (H + GY);
  const columns = Math.max(...[...placed.values()].map((p) => p.column)) + 1;
  const rows = Math.max(...[...placed.values()].map((p) => p.row)) + 1;
  return (
    <div role="region" aria-label="Version graph" tabIndex={0} className="max-h-[560px] overflow-auto">
      <div className="relative" style={{ width: columns * (W + GX) - GX + 4, height: rows * (H + GY) - GY + 4 }}>
        <svg aria-hidden className="absolute inset-0 h-full w-full">
          {of.edges.map((e) => {
            const [x1, y1, x2, y2] = [x(e.parent) + W, y(e.parent) + H / 2, x(e.child), y(e.child) + H / 2];
            const mid = x1 + GX / 2;
            const on = selected === e.parent || selected === e.child;
            return (
              <path
                key={`${e.parent}${e.child}`}
                d={`M${x1} ${y1}H${mid}V${y2}H${x2}`}
                fill="none"
                stroke={on ? "var(--ink)" : "var(--rule-strong)"}
                strokeWidth={on ? 2 : 1}
              />
            );
          })}
        </svg>
        {of.nodes.map((n) => {
          const active = n.active_in.length > 0;
          const last = n.results.at(-1);
          return (
            <button
              key={n.version_hash}
              type="button"
              aria-pressed={selected === n.version_hash}
              onClick={() => select(selected === n.version_hash ? "" : n.version_hash)}
              className={`absolute overflow-hidden border bg-surface px-2.5 py-1.5 text-left text-[13px] leading-[1.45] hover:bg-sunk ${
                selected === n.version_hash ? "border-ink outline-2 outline-ink" : active ? "border-ink" : "border-rule-strong"
              }`}
              style={{ left: x(n.version_hash), top: y(n.version_hash), width: W, height: H }}
            >
              <span className="flex justify-between gap-2">
                <span className="truncate font-medium">{title(n)}</span>
                <span className="shrink-0 text-ink-2">g{n.generation}</span>
              </span>
              <span className="flex justify-between gap-2">
                {n.candidate_status !== null ? (
                  <Status of={n.candidate_status} />
                ) : (
                  <span className="font-mono text-[12px] text-ink-2">{shortHash(n.version_hash)}</span>
                )}
                <span className="shrink-0 tabular-nums">
                  {last?.success.value != null ? percent(last.success.value) : n.selection_gain !== null ? points(n.selection_gain) : ""}
                </span>
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function Version({ hash, node, select }: { hash: string; node: Node | undefined; select: (h: string) => void }) {
  const version = useApi<Schemas["VersionOut"]>(`/versions/${hash}`);
  return (
    <Panel
      title={node === undefined ? `Version ${shortHash(hash)}` : `${title(node)}, generation ${node.generation}`}
      note={node?.description ?? undefined}
      actions={
        <button type="button" className="btn" onClick={() => select("")}>
          Close
        </button>
      }
    >
      <Load of={version}>
        {(v) => (
          <div className="grid gap-8 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
            <div className="space-y-5">
              <Facts
                rows={[
                  ["Hash", <span key="h" className="font-mono text-[12.5px]">{v.version_hash.replace("sha256:", "")}</span>],
                  ["Created", when(v.created_at)],
                  ["Active in", node === undefined || node.active_in.length === 0 ? "no experiment" : node.active_in.join(", ")],
                  [
                    "Candidate",
                    node?.candidate_id == null ? (
                      "none, not proposed by the learner"
                    ) : (
                      <Link key="c" className="underline" href={`/approvals?candidate=${node.candidate_id}`}>
                        evidence and decision
                      </Link>
                    ),
                  ],
                  ["Gain on selection", node?.selection_gain == null ? "not evaluated" : points(node.selection_gain, 1)],
                ]}
              />
              <div>
                <h3 className="mb-1">Results on held-out tasks</h3>
                {node === undefined || node.results.length === 0 ? (
                  <p className="text-ink-2">Not measured, or withheld until its study is complete.</p>
                ) : (
                  <ul>
                    {node.results.map((r) => (
                      <li key={`${r.experiment_id}${r.generation}`}>
                        {percent(r.success.value, 1)}{" "}
                        <span className="text-ink-2">
                          at generation {r.generation} of {r.experiment_id}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
            <div className="min-w-0">
              <h3 className="mb-2">{v.parents.length === 0 ? "The initial agent" : "Changes from its parent"}</h3>
              {v.parents.length === 0 ? (
                <pre className="code max-h-96 overflow-y-auto bg-sunk px-3 py-2">{v.bundle.instructions.system}</pre>
              ) : (
                <Changes of={v.changes} />
              )}
            </div>
          </div>
        )}
      </Load>
    </Panel>
  );
}
