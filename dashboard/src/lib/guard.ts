/** Pure request checks, kept apart from the server code so they can be tested. */

const LOCAL = /^(127\.0\.0\.1|localhost)(:\d{1,5})?$/;

/** A page elsewhere that points its own name at this machine (DNS rebinding) sends its own name as Host. */
export function localHost(host: string | null): boolean {
  return host !== null && LOCAL.test(host);
}

/** Requests that change something must come from this dashboard's own pages. */
export function sameOrigin(headers: Headers): boolean {
  const origin = headers.get("origin");
  const host = headers.get("host");
  return origin !== null && localHost(host) && origin === `http://${host}`;
}

const ID = "[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}";
const DECISION = new RegExp(`^evolution/candidates/${ID}/decision$`);

/** The API path for a dashboard request, or null if the dashboard does not forward it. */
export function apiPath(method: string, segments: readonly string[]): string | null {
  if (segments.some((s) => s === "" || s === "." || s === ".." || /[/\\]/.test(s))) return null;
  const path = segments.map((s) => encodeURIComponent(s).replaceAll("%3A", ":")).join("/");
  if (method === "GET") return path;
  return method === "POST" && DECISION.test(path) ? path : null;
}
