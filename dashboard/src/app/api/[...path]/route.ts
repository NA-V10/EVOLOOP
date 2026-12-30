import type { NextRequest } from "next/server";
import { apiPath, localHost, sameOrigin } from "@/lib/guard";
import { API, COOKIE, problem, tokenOf } from "@/lib/server";

export const dynamic = "force-dynamic";
const MAX_BODY = 10_000;

/** Forwards a signed-in browser's request to the API and adds the token, which the browser never sees. */
async function forward(request: NextRequest, context: { params: Promise<{ path: string[] }> }): Promise<Response> {
  if (!localHost(request.headers.get("host"))) return problem(400, "Bad Request", "unknown host");
  const path = apiPath(request.method, (await context.params).path);
  if (path === null) return problem(404, "Not Found", "the dashboard does not forward this request");
  const token = tokenOf(request.cookies.get(COOKIE)?.value);
  if (token === null) return problem(401, "Unauthorized", "sign in first");
  const headers = new Headers({ authorization: `Bearer ${token}` });
  let body: string | undefined;
  if (request.method === "POST") {
    if (!sameOrigin(request.headers)) return problem(403, "Forbidden", "the request came from another site");
    body = await request.text();
    if (body.length > MAX_BODY) return problem(413, "Content Too Large", "the request is too large");
    headers.set("content-type", "application/json");
  }
  const last = request.headers.get("last-event-id");
  if (last !== null) headers.set("last-event-id", last);
  try {
    const answer = await fetch(`${API}/api/${path}${request.nextUrl.search}`, {
      method: request.method,
      headers,
      body,
      cache: "no-store",
      redirect: "error",
      signal: request.signal,
    });
    return new Response(answer.body, {
      status: answer.status,
      headers: {
        "content-type": answer.headers.get("content-type") ?? "application/octet-stream",
        "cache-control": "no-store, no-transform",
      },
    });
  } catch {
    return problem(502, "Bad Gateway", "the EvoLoop API does not answer; start it with: evoloop api serve");
  }
}

export const GET = forward;
export const POST = forward;
