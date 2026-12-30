"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import type { components } from "./api-types";
import { useLive } from "./live";

export type Schemas = components["schemas"];
export type Metric = Schemas["MetricValue"];
export type Trajectory = Schemas["TrajectoryOut"];
export type TrajectoryEvent = Schemas["EventPage"]["items"][number];
export type Page<T> = { items: T[]; next_cursor?: string | null };

export class ApiProblem extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { ...init, cache: "no-store" });
  } catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new ApiProblem(0, "The dashboard server does not answer.");
  }
  if (response.ok) return (await response.json()) as T;
  if (response.status === 401) window.location.assign("/login");
  const problem = (await response.json().catch(() => null)) as { detail?: string } | null;
  throw new ApiProblem(response.status, problem?.detail ?? response.statusText);
}

export type Loaded<T> = { data: T | null; error: ApiProblem | null; loading: boolean; reload: () => void };

/** Loads a path and again whenever the live state changes. The last answer stays on screen while a new one loads. */
export function useApi<T>(path: string | null): Loaded<T> {
  const { revision } = useLive();
  const [state, setState] = useState<{ path: string | null; data: T | null; error: ApiProblem | null }>({
    path: null,
    data: null,
    error: null,
  });
  const [round, setRound] = useState(0);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (path === null) return;
    const abort = new AbortController();
    const timer = setTimeout(() => {
      setBusy(true);
      request<T>(path, { signal: abort.signal })
        .then((data) => setState({ path, data, error: null }))
        .catch((error: unknown) => {
          if (abort.signal.aborted) return;
          const known = error instanceof ApiProblem ? error : new ApiProblem(0, "Unexpected answer.");
          setState((old) => ({ path, data: old.path === path ? old.data : null, error: known }));
        })
        .finally(() => {
          if (!abort.signal.aborted) setBusy(false);
        });
    }, 0);
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [path, revision, round]);
  const reload = useCallback(() => setRound((n) => n + 1), []);
  const current = path !== null && state.path === path;
  return {
    data: path === null ? null : state.data,
    error: current ? state.error : null,
    loading: path !== null && (busy || !current),
    reload,
  };
}

/** A cursor-paged list with "load more". Changing the path starts over. */
export function usePages<T>(path: string): Loaded<T[]> & { more: (() => void) | null } {
  const first = useApi<Page<T>>(path);
  const [extra, setExtra] = useState<{ base: Page<T> | null; items: T[]; cursor: string | null }>({
    base: null,
    items: [],
    cursor: null,
  });
  const running = useRef(false);
  const fresh = extra.base !== first.data;
  const items = first.data === null ? null : fresh ? first.data.items : [...first.data.items, ...extra.items];
  const cursor = fresh ? (first.data?.next_cursor ?? null) : extra.cursor;
  const more = useCallback(() => {
    if (cursor === null || running.current || first.data === null) return;
    running.current = true;
    const base = first.data;
    request<Page<T>>(`${path}${path.includes("?") ? "&" : "?"}after=${cursor}`)
      .then((page) =>
        setExtra((old) => ({
          base,
          items: old.base === base ? [...old.items, ...page.items] : page.items,
          cursor: page.next_cursor ?? null,
        })),
      )
      .catch(() => first.reload())
      .finally(() => {
        running.current = false;
      });
  }, [cursor, first, path]);
  return { data: items, error: first.error, loading: first.loading, reload: first.reload, more: cursor === null ? null : more };
}

export function query(params: Record<string, string | number | boolean | null | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params))
    if (value !== null && value !== undefined && value !== "") search.set(key, String(value));
  const text = search.toString();
  return text === "" ? "" : `?${text}`;
}
