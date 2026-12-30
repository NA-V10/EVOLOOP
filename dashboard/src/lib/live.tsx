"use client";
import { createContext, type ReactNode, useContext, useEffect, useState } from "react";
import type { components } from "./api-types";
import { whileVisible } from "./stream";

type LiveState = components["schemas"]["LiveState"];
type Live = { state: LiveState | null; connected: boolean; revision: number };

const Context = createContext<Live>({ state: null, connected: false, revision: 0 });
export const useLive = () => useContext(Context);

/** What a view must reload for: a run that started or ended, a finished step, an approval. Not every single event. */
function signature(s: LiveState): string {
  const steps = s.experiments.map((e) => `${e.experiment_id}@${e.last_step_at}`);
  return JSON.stringify([s.running.map((r) => r.trajectory_id), s.withheld_running, steps, s.pending_approvals]);
}

export function LiveProvider({ children }: { children: ReactNode }) {
  const [live, setLive] = useState<Live & { signature: string }>({
    state: null,
    connected: false,
    revision: 0,
    signature: "",
  });
  useEffect(
    () =>
      whileVisible(() => {
        const source = new EventSource("/api/live");
        source.addEventListener("state", (message: MessageEvent<string>) => {
          const state = JSON.parse(message.data) as LiveState;
          const next = signature(state);
          setLive((old) => ({
            state,
            connected: true,
            signature: next,
            // the first state is not a change: the views are loading already
            revision: old.signature === "" || old.signature === next ? old.revision : old.revision + 1,
          }));
        });
        source.onerror = () => setLive((old) => ({ ...old, connected: false }));
        return source;
      }),
    [],
  );
  return <Context.Provider value={live}>{children}</Context.Provider>;
}
