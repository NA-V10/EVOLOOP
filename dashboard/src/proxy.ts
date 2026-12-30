import { type NextRequest, NextResponse } from "next/server";
import { localHost } from "@/lib/guard";

/**
 * A strict content policy on every page. Task text, tool output and lessons shown here were written by models, so a
 * script smuggled into them must not run even if escaping ever failed.
 */
export function proxy(request: NextRequest): Response {
  if (!localHost(request.headers.get("host"))) return new Response("unknown host", { status: 400 });
  const nonce = btoa(crypto.randomUUID());
  const dev = process.env.NODE_ENV === "development";
  const policy = [
    "default-src 'none'",
    `script-src 'self' 'nonce-${nonce}'${dev ? " 'unsafe-eval'" : ""}`,
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self'",
    "img-src 'self' data:",
    "connect-src 'self'",
    "form-action 'self'",
    "base-uri 'none'",
    "frame-ancestors 'none'",
  ].join("; ");
  const headers = new Headers(request.headers);
  headers.set("x-nonce", nonce);
  headers.set("content-security-policy", policy);
  const response = NextResponse.next({ request: { headers } });
  response.headers.set("content-security-policy", policy);
  return response;
}

export const config = { matcher: ["/((?!_next/static|api/|session).*)"] };
