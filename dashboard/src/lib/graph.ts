/** Layered layout for the lineage: a node's column is its longest distance from a root, rows keep families together. */

export type Placed = { id: string; column: number; row: number };

export function layered(ids: readonly string[], edges: readonly { parent: string; child: string }[]): Placed[] {
  const known = new Set(ids);
  const children = new Map<string, string[]>();
  const parents = new Map<string, string[]>();
  for (const { parent, child } of edges) {
    if (!known.has(parent) || !known.has(child)) continue;
    children.set(parent, [...(children.get(parent) ?? []), child]);
    parents.set(child, [...(parents.get(child) ?? []), parent]);
  }
  const column = new Map<string, number>();
  const depth = (id: string, path: ReadonlySet<string>): number => {
    const done = column.get(id);
    if (done !== undefined) return done;
    if (path.has(id)) return 0; // a cycle cannot occur in a lineage; never loop on bad data
    const next = new Set(path).add(id);
    const value = Math.max(-1, ...(parents.get(id) ?? []).map((p) => depth(p, next))) + 1;
    column.set(id, value);
    return value;
  };
  for (const id of ids) depth(id, new Set());
  const row = new Map<string, number>();
  let free = 0;
  // depth first: the first child continues its parent's row, every other child opens a new one below
  const place = (id: string, at: number) => {
    if (row.has(id)) return;
    row.set(id, at);
    let first = true;
    for (const child of children.get(id) ?? []) {
      if (row.has(child)) continue;
      if (first) place(child, at);
      else place(child, ++free);
      first = false;
    }
  };
  for (const id of ids) {
    if (row.has(id) || (parents.get(id) ?? []).length > 0) continue;
    place(id, row.size === 0 ? 0 : ++free);
  }
  for (const id of ids) if (!row.has(id)) row.set(id, ++free);
  return ids.map((id) => ({ id, column: column.get(id) ?? 0, row: row.get(id) ?? 0 }));
}

/** Everything reachable from `start` in either direction, for highlighting. */
export function connected(start: string, edges: readonly { source: string; target: string }[]): Set<string> {
  const out = new Set([start]);
  for (const forward of [true, false]) {
    const todo = [start];
    while (todo.length > 0) {
      const at = todo.pop();
      for (const e of edges) {
        const [from, to] = forward ? [e.source, e.target] : [e.target, e.source];
        if (from === at && !out.has(to)) {
          out.add(to);
          todo.push(to);
        }
      }
    }
  }
  return out;
}

/** Round tick values from 0 to at least `max`. */
export function ticks(max: number, wanted = 4): number[] {
  if (!(max > 0)) return [0, 1];
  const raw = max / wanted;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999) ?? raw;
  const out = [];
  for (let i = 0; i <= Math.ceil(max / step - 1e-9); i++) out.push(Number((i * step).toPrecision(12)));
  return out;
}
