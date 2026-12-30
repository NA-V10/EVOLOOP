import { afterEach, expect, test, vi } from "vitest";
import { whileVisible } from "./stream";

afterEach(() => vi.unstubAllGlobals());

test("a hidden tab holds no connection, and a tab that comes back opens one again", () => {
  const page = Object.assign(new EventTarget(), { visibilityState: "visible" });
  vi.stubGlobal("document", page);
  let open = 0;
  const show = (state: string) => {
    page.visibilityState = state;
    page.dispatchEvent(new Event("visibilitychange"));
  };
  const stop = whileVisible(() => {
    open += 1;
    return { close: () => (open -= 1) } as unknown as EventSource;
  });
  expect(open).toBe(1);
  show("visible");
  expect(open).toBe(1);
  show("hidden");
  expect(open).toBe(0);
  show("visible");
  expect(open).toBe(1);
  stop();
  expect(open).toBe(0);
  show("visible");
  expect(open).toBe(0);
});
