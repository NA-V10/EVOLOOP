import { expect, test } from "vitest";
import { connected, layered, ticks } from "./graph";

test("children stand right of every parent and no two versions share a cell", () => {
  const ids = ["v0", "a", "b", "c", "d", "other"];
  const edges = [
    { parent: "v0", child: "a" },
    { parent: "v0", child: "b" },
    { parent: "a", child: "c" },
    { parent: "b", child: "d" },
    { parent: "a", child: "d" },
    { parent: "gone", child: "a" },
  ];
  const at = new Map(layered(ids, edges).map((p) => [p.id, p]));
  for (const { parent, child } of edges.slice(0, 5)) expect(at.get(child)!.column).toBeGreaterThan(at.get(parent)!.column);
  expect(new Set([...at.values()].map((p) => `${p.column}/${p.row}`)).size).toBe(ids.length);
  expect(at.get("a")!.row).toBe(at.get("v0")!.row);
});

test("a cycle in bad data does not hang the page", () => {
  const edges = [
    { parent: "a", child: "b" },
    { parent: "b", child: "a" },
  ];
  expect(layered(["a", "b"], edges)).toHaveLength(2);
});

test("highlighting follows sources and consequences, not siblings", () => {
  const edges = [
    { source: "run", target: "lesson" },
    { source: "run", target: "other" },
    { source: "lesson", target: "item" },
  ];
  expect(connected("lesson", edges)).toEqual(new Set(["lesson", "item", "run"]));
});

test("axis ticks are round and cover the data", () => {
  expect(ticks(1)).toEqual([0, 0.25, 0.5, 0.75, 1]);
  expect(ticks(0.0137)).toEqual([0, 0.005, 0.01, 0.015]);
  expect(ticks(0)).toEqual([0, 1]);
});
