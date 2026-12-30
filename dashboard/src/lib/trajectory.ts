"use client";
import { useEffect, useState } from "react";
import type { TrajectoryEvent } from "./api";
import { whileVisible } from "./stream";

/** The events of a run: all stored ones at once, then new ones as they are written, until the run ends. */
export function useEvents(id: string): { events: TrajectoryEvent[]; ended: boolean; failed: boolean } {
  const [state, setState] = useState<{ id: string; events: TrajectoryEvent[]; ended: boolean; failed: boolean }>({
    id,
    events: [],
    ended: false,
    failed: false,
  });
  useEffect(() => {
    let queue: TrajectoryEvent[] = [];
    let timer: ReturnType<typeof setTimeout> | null = null;
    const flush = (ended = false) => {
      timer = null;
      const added = queue;
      queue = [];
      setState((old) => {
        const before = old.id === id ? old.events : [];
        const last = before.at(-1)?.seq ?? -1;
        return { id, events: [...before, ...added.filter((e) => e.seq > last)], ended: ended || (old.id === id && old.ended), failed: false };
      });
    };
    let done = false;
    const stop = whileVisible(() => {
      const source = new EventSource(`/api/trajectories/${id}/stream`);
      if (done) source.close();
      source.addEventListener("trajectory_event", (m: MessageEvent<string>) => {
        queue.push(JSON.parse(m.data) as TrajectoryEvent);
        timer ??= setTimeout(flush, 60);
      });
      source.addEventListener("end", () => {
        done = true;
        if (timer !== null) clearTimeout(timer);
        flush(true);
        source.close();
      });
      source.onerror = () => setState((old) => ({ ...(old.id === id ? old : { id, events: [], ended: false }), failed: true }));
      return source;
    });
    return () => {
      if (timer !== null) clearTimeout(timer);
      stop();
    };
  }, [id]);
  return state.id === id ? state : { events: [], ended: false, failed: false };
}

export type Step = {
  key: string;
  /** Sequence numbers of the events in this step. */
  first: number;
  last: number;
  kind: "tool" | "model" | "test" | "error" | "note";
  title: string;
  detail: string | null;
  start: number;
  end: number;
  bad: boolean;
  events: TrajectoryEvent[];
};

const time = (e: TrajectoryEvent) => Date.parse(e.ts);

/** Groups raw events into steps: one tool call with its choice, arguments, result, edits and test report is one step. */
export function steps(events: readonly TrajectoryEvent[]): Step[] {
  const out: Step[] = [];
  const calls = new Map<string, Step>();
  let open: Step | null = null;
  const begin = (e: TrajectoryEvent, kind: Step["kind"], title: string, detail: string | null, bad = false): Step => {
    const at = time(e);
    const step: Step = { key: `${e.seq}`, first: e.seq, last: e.seq, kind, title, detail, start: at, end: at, bad, events: [e] };
    out.push(step);
    return step;
  };
  const join = (step: Step, e: TrajectoryEvent) => {
    step.events.push(e);
    step.last = e.seq;
    step.end = Math.max(step.end, time(e));
  };
  for (const e of events) {
    switch (e.type) {
      case "tool_selected":
        open = begin(e, "tool", e.tool, e.rationale);
        calls.set(e.call_id, open);
        break;
      case "tool_invoked":
      case "tool_response": {
        const step = calls.get(e.call_id);
        if (step === undefined) {
          open = begin(e, "tool", e.type === "tool_invoked" ? e.tool : "tool", e.summary ?? null);
          calls.set(e.call_id, open);
        } else join(step, e);
        if (e.type === "tool_response" && e.exit_code != null && e.exit_code !== 0) (step ?? open)!.bad = true;
        break;
      }
      case "policy_violation": {
        const step = calls.get(e.call_id);
        if (step === undefined) begin(e, "error", `blocked: ${e.rule}`, e.detail, true);
        else {
          join(step, e);
          step.bad = true;
        }
        break;
      }
      case "file_modified":
      case "test_executed":
      case "test_result":
      case "skill_invoked":
        if (open === null) open = begin(e, "note", e.type.replaceAll("_", " "), e.summary ?? null);
        else join(open, e);
        if (e.type === "test_result" || e.type === "test_executed") open.kind = "test";
        if (e.type === "test_result" && e.failed + e.errors > 0) open.bad = true;
        break;
      case "model_call": {
        const step = begin(e, "model", e.workload === "coder" ? "model call" : `model call (${e.workload})`, null);
        step.start -= e.latency_ms;
        open = null;
        break;
      }
      case "error_encountered":
        begin(e, "error", `${e.source} error`, e.message, true);
        break;
      case "plan_created":
        begin(e, "note", "plan", e.steps.map((s, i) => `${i + 1}. ${s}`).join("\n"));
        break;
      case "context_retrieved":
        begin(e, "note", "memory retrieved", `${(e.item_ids ?? []).length} items`);
        break;
      case "recovery_attempted":
        begin(e, "note", "recovery", e.strategy);
        break;
      case "task_received":
        begin(e, "note", "task received", e.summary ?? null);
        break;
      case "task_completed":
        begin(e, "note", `ended: ${e.outcome.replaceAll("_", " ")}`, e.summary ?? null, e.outcome !== "finished");
        break;
    }
  }
  return out;
}
