import { expect, test } from "vitest";
import type { TrajectoryEvent } from "./api";
import { steps } from "./trajectory";

const at = (seq: number) => ({ trajectory_id: "t", seq, ts: new Date(1_800_000_000_000 + seq * 1000).toISOString(), summary: "" });
const call = (seq: number, type: string, more: object): TrajectoryEvent => ({ ...at(seq), type, ...more }) as unknown as TrajectoryEvent;

test("a tool call is one step with its edits and test report; every event is in exactly one step", () => {
  const events = [
    call(0, "task_received", { task_id: "x", agent_version_hash: "h" }),
    call(1, "model_call", { workload: "coder", latency_ms: 700, cost_usd: 0, usage: {}, model_id_reported: "m" }),
    call(2, "tool_selected", { call_id: "a", tool: "run_tests", rationale: "check" }),
    call(3, "tool_invoked", { call_id: "a", tool: "run_tests" }),
    call(4, "tool_response", { call_id: "a", exit_code: 0 }),
    call(5, "test_executed", { command: ["pytest"] }),
    call(6, "test_result", { passed: 3, failed: 1, errors: 0 }),
    call(7, "error_encountered", { source: "agent", message: "invalid call" }),
    call(8, "task_completed", { outcome: "budget_exceeded" }),
  ];
  const found = steps(events);
  expect(found.map((s) => [s.title, s.bad])).toEqual([
    ["task received", false],
    ["model call", false],
    ["run_tests", true],
    ["agent error", true],
    ["ended: budget exceeded", true],
  ]);
  expect(found[2]).toMatchObject({ kind: "test", first: 2, last: 6 });
  expect(found[1]!.end - found[1]!.start).toBe(700);
  expect(found.flatMap((s) => s.events.map((e) => e.seq))).toEqual(events.map((e) => e.seq));
});
