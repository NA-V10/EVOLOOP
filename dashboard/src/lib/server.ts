import "server-only";
import { randomBytes } from "node:crypto";

/**
 * Login sessions of this dashboard server. The browser only ever gets a random session id; the API token stays in this
 * process's memory. (Cookies are shared between ports of one host, so a token in a cookie would reach every other
 * local server.) A restart signs everyone out.
 */
export const COOKIE = "evoloop_session";
export const API = process.env.EVOLOOP_API_URL ?? "http://127.0.0.1:58000";
const LIFETIME = 12 * 60 * 60 * 1000;

type Entry = { token: string; expires: number };
const store = globalThis as typeof globalThis & { evoloopSessions?: Map<string, Entry> };
const sessions = (store.evoloopSessions ??= new Map<string, Entry>());

export function openSession(token: string): { id: string; maxAge: number } {
  const now = Date.now();
  for (const [id, entry] of sessions) if (entry.expires < now) sessions.delete(id);
  const id = randomBytes(32).toString("base64url");
  sessions.set(id, { token, expires: now + LIFETIME });
  return { id, maxAge: LIFETIME / 1000 };
}

export function tokenOf(id: string | undefined): string | null {
  const entry = id === undefined ? undefined : sessions.get(id);
  return entry !== undefined && entry.expires > Date.now() ? entry.token : null;
}

export function closeSession(id: string | undefined): void {
  if (id !== undefined) sessions.delete(id);
}

export function problem(status: number, title: string, detail: string): Response {
  return new Response(JSON.stringify({ type: "about:blank", title, status, detail }), {
    status,
    headers: { "content-type": "application/problem+json", "cache-control": "no-store" },
  });
}
