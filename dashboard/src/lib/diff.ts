/** The changed lines of a text with a few lines around them, in the notation of a unified diff. */
export function lineDiff(before: string, after: string, around = 2): string {
  const [a, b] = [before.split("\n"), after.split("\n")];
  // longest common subsequence of lines; harness texts have at most a few hundred
  const table = Array.from({ length: a.length + 1 }, () => new Uint32Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      table[i]![j] = a[i] === b[j] ? table[i + 1]![j + 1]! + 1 : Math.max(table[i + 1]![j]!, table[i]![j + 1]!);
  const lines: string[] = [];
  let [i, j] = [0, 0];
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      lines.push(` ${a[i]}`);
      i += 1;
      j += 1;
    } else if (i < a.length && (j === b.length || table[i + 1]![j]! >= table[i]![j + 1]!)) lines.push(`-${a[i++]}`);
    else lines.push(`+${b[j++]}`);
  }
  const keep = lines.map((_, n) => lines.slice(Math.max(0, n - around), n + around + 1).some((x) => !x.startsWith(" ")));
  const out: string[] = [];
  lines.forEach((line, n) => {
    if (keep[n]) out.push(line);
    else if (n === 0 || keep[n - 1]) {
      const end = keep.indexOf(true, n);
      const skipped = (end === -1 ? lines.length : end) - n;
      out.push(`@@ ${skipped} unchanged ${skipped === 1 ? "line" : "lines"}`);
    }
  });
  return out.join("\n");
}
