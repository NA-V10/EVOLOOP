import type { Schemas } from "./api";

/** One colour per experiment arm, always the same one, whatever else is on screen. */
const ARMS = ["B0", "B1", "B2", "B3", "B4"];
export function armColor(arm: string | null): string {
  const i = arm === null ? -1 : ARMS.indexOf(arm);
  return i >= 0 ? `var(--s${i + 1})` : "var(--neutral)";
}

export const ARM_TEXT: Record<string, string> = {
  B0: "fixed agent",
  B1: "episodic memory",
  B2: "memory and skills",
  B3: "evolution, uniform choice",
  B4: "evolution, learned choice (REPO)",
};

export function armText(arm: string | null): string {
  return arm === null ? "" : (ARM_TEXT[arm] ?? "ablation");
}

export const PURPOSES = ["train", "skill_trial", "selection_eval", "test_eval", "pilot"] as const;
export const PURPOSE_TEXT: Record<string, string> = {
  train: "training",
  skill_trial: "skill trial",
  selection_eval: "candidate evaluation",
  test_eval: "held-out test",
  pilot: "pilot",
};
export const OUTCOMES = ["finished", "agent_error", "env_error", "budget_exceeded", "safety_stop"] as const;
export const CATEGORIES = [
  "planning",
  "repo_understanding",
  "context_retrieval",
  "tool_selection",
  "incorrect_modification",
  "test_interpretation",
  "recovery",
  "inefficient_workflow",
  "other",
] as const;

type Experiment = Schemas["ExperimentOut"];

export function experimentOptions(all: readonly Experiment[] | null): [string, string][] {
  return (all ?? []).map((e) => [e.experiment_id, e.recorded ? e.experiment_id : `${e.experiment_id} (pilot)`]);
}
