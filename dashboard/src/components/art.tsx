import type { ReactNode } from "react";

/** A lineage that branches: most changes end, one line goes on. The product's mark, and the drawing beside the sign-in. */
export function Logo() {
  return (
    <svg aria-hidden width="26" height="26" viewBox="0 0 26 26" fill="none" strokeWidth="2" strokeLinecap="round" className="logo shrink-0">
      <path d="M4 13H9C13 13 12 5 16 5" stroke="var(--rule-strong)" pathLength={1} className="draw" />
      <path d="M4 13H9C13 13 12 21 16 21" stroke="var(--rule-strong)" pathLength={1} className="draw" />
      <path d="M4 13H21" stroke="var(--accent)" pathLength={1} className="draw" />
      <circle cx="4" cy="13" r="2.4" fill="var(--accent)" />
      <circle cx="22" cy="13" r="2.8" fill="var(--accent)" className="logo-tip" />
    </svg>
  );
}

const PATHS: Record<string, ReactNode> = {
  "/": <path d="M3 15 7.5 10l3.5 3L17 5M12.5 5H17v4.5" />,
  "/lineage": (
    <>
      <path d="M6 10h2.5c3 0 1.5-5 5-5M8.5 10c3 0 1.5 5 5 5" />
      <circle cx="4" cy="10" r="1.9" />
      <circle cx="15.5" cy="5" r="1.9" />
      <circle cx="15.5" cy="15" r="1.9" />
    </>
  ),
  "/experience": <path d="M4 4.5h9.5L16 7v8.5H4zM7 8.5h5M7 11.5h6" />,
  "/memory": (
    <>
      <ellipse cx="10" cy="5" rx="6" ry="2.3" />
      <path d="M4 5v10c0 1.3 2.7 2.3 6 2.3s6-1 6-2.3V5M4 10c0 1.3 2.7 2.3 6 2.3s6-1 6-2.3" />
    </>
  ),
  "/learning": <path d="M8 3v5L3.8 15.2A1.2 1.2 0 0 0 4.9 17h10.2a1.2 1.2 0 0 0 1.1-1.8L12 8V3M6.8 3h6.4M6 12.5h8" />,
  "/experiments": <path d="M4 3.5V16.5H17M8 13v-3M11.5 13V6M15 13V8.5" />,
  "/debugger": <path d="M3.5 5h13M3.5 10h7M3.5 15h10M14 8l3 2-3 2z" />,
  "/approvals": <path d="M10 2.8 16 5v4.8c0 3.7-2.5 6.2-6 7.4-3.5-1.2-6-3.7-6-7.4V5zM7.3 9.8l2 2 3.5-3.8" />,
};

export function ViewIcon({ of }: { of: string }) {
  return (
    <svg
      aria-hidden
      width="19"
      height="19"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="shrink-0"
    >
      {PATHS[of]}
    </svg>
  );
}

type Branch = { d: string; x: number; y: number; column: number; alive: boolean };

/** Fixed numbers, so the server and the browser draw the same tree. It is a drawing, not data. */
function grow(): Branch[] {
  const [step, survivors] = [104, [400, 330, 440, 380, 290, 360, 300]];
  const spread = [
    [-150, -70, 90, 170],
    [-120, 95, 190],
    [-190, -95, 80],
    [-85, 90, 175],
    [-170, -80, 100],
    [-90, 85, 180],
  ];
  return spread.flatMap((others, i) => {
    const [x1, y1] = [40 + i * step, survivors[i] ?? 0];
    const x2 = x1 + step;
    const next = survivors[i + 1] ?? 0;
    return [...others.map((o) => ({ y: next + o, alive: false })), { y: next, alive: true }].map(({ y, alive }) => ({
      d: `M${x1} ${y1}C${x1 + 60} ${y1} ${x2 - 60} ${y} ${x2} ${y}`,
      x: x2,
      y,
      column: i,
      alive,
    }));
  });
}

export function GrowingTree() {
  const branches = grow();
  return (
    <svg aria-hidden viewBox="0 0 700 800" preserveAspectRatio="xMidYMid slice" fill="none" className="h-full w-full">
      <circle cx="40" cy="400" r="6" fill="var(--accent)" />
      {branches.map((b) => {
        const wait = { animationDelay: `${b.column * 260 + (b.alive ? 120 : 0)}ms` };
        const color = b.alive ? "var(--accent)" : "var(--rule-strong)";
        return (
          <g key={b.d}>
            <path d={b.d} stroke={color} strokeWidth={b.alive ? 2.5 : 1.25} pathLength={1} className="draw" style={wait} />
            {b.alive && <path d={b.d} stroke="var(--ink)" strokeWidth={2.5} strokeDasharray="6 220" className="flow-slow" />}
            <circle
              cx={b.x}
              cy={b.y}
              r={b.alive ? 6 : 4}
              fill={b.alive ? color : "var(--page)"}
              stroke={color}
              strokeWidth={1.25}
              className="pop"
              style={{ animationDelay: `${b.column * 260 + 420}ms` }}
            />
          </g>
        );
      })}
    </svg>
  );
}
