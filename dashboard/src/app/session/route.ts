import type { NextRequest } from "next/server";
import { NextResponse } from "next/server";
import { sameOrigin } from "@/lib/guard";
import { API, closeSession, COOKIE, openSession, problem } from "@/lib/server";

export async function POST(request: NextRequest): Promise<Response> {
  if (!sameOrigin(request.headers)) return problem(403, "Forbidden", "the request came from another site");
  const body: unknown = await request.json().catch(() => null);
  const token = body !== null && typeof body === "object" && "token" in body ? body.token : null;
  if (typeof token !== "string" || !/^[\x21-\x7e]{1,512}$/.test(token))
    return problem(401, "Unauthorized", "that is not a valid token");
  let answer: Response;
  try {
    answer = await fetch(`${API}/api/session`, { headers: { authorization: `Bearer ${token}` }, cache: "no-store" });
  } catch {
    return problem(502, "Bad Gateway", "the EvoLoop API does not answer; start it with: evoloop api serve");
  }
  if (!answer.ok) return problem(401, "Unauthorized", "the API refused this token");
  const session = openSession(token);
  const response = NextResponse.json({ ok: true });
  response.cookies.set(COOKIE, session.id, { httpOnly: true, sameSite: "strict", path: "/", maxAge: session.maxAge });
  return response;
}

export async function DELETE(request: NextRequest): Promise<Response> {
  if (!sameOrigin(request.headers)) return problem(403, "Forbidden", "the request came from another site");
  closeSession(request.cookies.get(COOKIE)?.value);
  const response = NextResponse.json({ ok: true });
  response.cookies.delete(COOKIE);
  return response;
}
