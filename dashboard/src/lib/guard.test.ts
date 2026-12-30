import { expect, test } from "vitest";
import { apiPath, localHost, sameOrigin } from "./guard";

const id = "01a2b56e-aeef-7834-b75c-6984389b422e";
const head = (h: Record<string, string>) => new Headers(h);

test("only this machine's names are accepted as host", () => {
  for (const ok of ["127.0.0.1:53000", "localhost:53000", "localhost"]) expect(localHost(ok)).toBe(true);
  for (const bad of [null, "", "evil.example:53000", "127.0.0.1.evil.example", "localhost:1@evil"])
    expect(localHost(bad)).toBe(false);
});

test("a change needs an origin equal to the host", () => {
  const host = "127.0.0.1:53000";
  expect(sameOrigin(head({ host, origin: `http://${host}` }))).toBe(true);
  expect(sameOrigin(head({ host }))).toBe(false);
  expect(sameOrigin(head({ host, origin: "null" }))).toBe(false);
  expect(sameOrigin(head({ host, origin: "http://127.0.0.1:9999" }))).toBe(false);
  expect(sameOrigin(head({ host: "evil.example", origin: "http://evil.example" }))).toBe(false);
});

test("reads are forwarded; the only write is an approval decision", () => {
  expect(apiPath("GET", ["experiments", "s.b4-s1", "results"])).toBe("experiments/s.b4-s1/results");
  expect(apiPath("GET", ["versions", "sha256:ab"])).toBe("versions/sha256:ab");
  expect(apiPath("POST", ["evolution", "candidates", id, "decision"])).not.toBeNull();
  expect(apiPath("POST", ["evolution", "candidates", id])).toBeNull();
  expect(apiPath("DELETE", ["experiments"])).toBeNull();
  for (const bad of ["..", ".", "", "a/b", "a\\b"]) expect(apiPath("GET", ["tasks", bad])).toBeNull();
});
