import { expect, test } from "vitest";
import { duration, metric, NONE, percent, points, usd } from "./format";

test("missing values are a dash, never a zero", () => {
  expect([percent(null), points(undefined), usd(null), duration(null)]).toEqual([NONE, NONE, NONE, NONE]);
  expect(metric({ name: "LE", value: null, n: 0, reason: "no learning cost" }, String)).toEqual({
    text: NONE,
    note: "no learning cost",
  });
  expect(metric({ name: "P", value: 0, n: 4 }, percent)).toEqual({ text: "0%", note: null });
});

test("signs and small amounts", () => {
  expect([points(0.25), points(-0.1), points(0.001)]).toEqual(["+25 pts", "−10 pts", "0 pts"]);
  expect([usd(0), usd(0.00001), usd(0.0046), usd(12.5)]).toEqual(["$0", "<$0.0001", "$0.0046", "$12.50"]);
  expect([duration(12), duration(61_500), duration(3_700_000)]).toEqual(["12 ms", "1 min 1 s", "1 h 1 min"]);
});
