import { expect, test } from "vitest";
import { lineDiff } from "./diff";

test("shows added, removed and changed lines with their surroundings, and says how much it leaves out", () => {
  const before = ["a", "b", "c", "d", "e", "f"].join("\n");
  expect(lineDiff(before, `${before}\nnew`)).toBe("@@ 4 unchanged lines\n e\n f\n+new");
  expect(lineDiff(before, "a\nB\nc\nd\ne\nf", 1)).toBe(" a\n-b\n+B\n c\n@@ 3 unchanged lines");
  expect(lineDiff("same", "same")).toBe("@@ 1 unchanged line");
});
