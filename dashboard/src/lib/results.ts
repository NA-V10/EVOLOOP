"use client";
import { useEffect, useState } from "react";
import { ApiProblem, type Loaded, request, type Schemas } from "./api";
import { useLive } from "./live";

type Results = Schemas["ExperimentResults"];

/** The results of several experiments at once. */
export function useResults(ids: readonly string[]): Loaded<Record<string, Results>> {
  const { revision } = useLive();
  const [round, setRound] = useState(0);
  const key = JSON.stringify(ids);
  const [state, setState] = useState<{ key: string; data: Record<string, Results> | null; error: ApiProblem | null }>({
    key: "",
    data: null,
    error: null,
  });
  useEffect(() => {
    const abort = new AbortController();
    const wanted = JSON.parse(key) as string[];
    Promise.all(wanted.map((id) => request<Results>(`/experiments/${id}/results`, { signal: abort.signal })))
      .then((all) => setState({ key, data: Object.fromEntries(all.map((r) => [r.experiment_id, r])), error: null }))
      .catch((error: unknown) => {
        if (!abort.signal.aborted) setState({ key, data: null, error: error instanceof ApiProblem ? error : new ApiProblem(0, "Unexpected answer.") });
      });
    return () => abort.abort();
  }, [key, revision, round]);
  const current = state.key === key;
  return { data: current ? state.data : null, error: current ? state.error : null, loading: !current, reload: () => setRound((n) => n + 1) };
}
