"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { type ReactNode, useState } from "react";
import { Logo, ViewIcon } from "@/components/art";
import { Mark } from "@/components/ui";
import { useLive } from "@/lib/live";

const VIEWS = [
  ["/", "Evolution"],
  ["/lineage", "Agent lineage"],
  ["/experience", "Experience"],
  ["/memory", "Memory"],
  ["/learning", "Learning lab"],
  ["/experiments", "Experiments"],
  ["/debugger", "Execution"],
  ["/approvals", "Approvals"],
] as const;

function LiveStrip() {
  const { state, connected } = useLive();
  if (!connected)
    return (
      <span>
        <Mark kind={state === null ? "off" : "warning"} />
        {state === null ? "connecting" : "live updates lost, reconnecting"}
      </span>
    );
  const running = (state?.running.length ?? 0) + (state?.withheld_running ?? 0);
  if (running === 0)
    return (
      <span>
        <Mark kind="off" />
        nothing running
      </span>
    );
  return (
    <Link href="/debugger?running=true">
      <Mark kind="running" />
      {running} {running === 1 ? "run" : "runs"} in progress
    </Link>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const { state } = useLive();
  const [open, setOpen] = useState(false);
  const here = VIEWS.findLastIndex(([href]) => (href === "/" ? path === "/" : path.startsWith(href)));
  const pending = state?.pending_approvals ?? 0;
  const leave = async () => {
    await fetch("/session", { method: "DELETE" });
    // a full load, so that nothing already shown stays in this tab's memory
    window.location.replace("/login");
  };
  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[232px_minmax(0,1fr)]">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-20 focus:bg-surface focus:p-2">
        Skip to content
      </a>
      <div className="rail lg:sticky lg:top-0 lg:flex lg:h-screen lg:flex-col lg:overflow-y-auto">
        <div className="flex items-center justify-between px-5 py-4 lg:py-6">
          <Link href="/" className="flex items-center gap-2.5 text-[18px] font-semibold tracking-[-0.01em]">
            <Logo />
            EvoLoop
          </Link>
          <button
            type="button"
            className="btn lg:hidden"
            aria-expanded={open}
            aria-controls="views"
            onClick={() => setOpen((x) => !x)}
          >
            Views
          </button>
        </div>
        <nav id="views" aria-label="Views" className={`${open ? "" : "max-lg:hidden"} lg:flex-1`}>
          <div className="relative px-3 max-lg:pb-3">
            {here >= 0 && (
              <div
                aria-hidden
                className="absolute inset-x-3 top-0 h-10 rounded-lg bg-accent-soft shadow-[inset_3px_0_var(--accent)] transition-transform duration-500 ease-[var(--out)]"
                style={{ transform: `translateY(${here * 100}%)` }}
              />
            )}
            <ul className="relative">
              {VIEWS.map(([href, name], i) => (
                <li key={href}>
                  <Link
                    href={href}
                    aria-current={i === here ? "page" : undefined}
                    onClick={() => setOpen(false)}
                    className={`group relative flex h-10 items-center gap-3 rounded-lg px-3.5 transition-colors ${
                      i === here ? "font-semibold text-ink" : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    <span className={`transition-transform duration-300 ease-[var(--spring)] group-hover:scale-115 ${i === here ? "text-accent" : ""}`}>
                      <ViewIcon of={href} />
                    </span>
                    {name}
                    {href === "/approvals" && pending > 0 && (
                      <span className="ml-auto text-[13px] font-medium" aria-label={`${pending} waiting`}>
                        <Mark kind="warning" />
                        {pending}
                      </span>
                    )}
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        </nav>
        <div className="flex justify-between gap-4 px-5 py-3 text-[13px] text-ink-2 lg:mx-3 lg:mb-3 lg:flex-col lg:gap-2 lg:border-t lg:border-rule lg:px-3.5 lg:py-4" aria-live="polite">
          <LiveStrip />
          <button type="button" className="w-fit underline underline-offset-3 transition-colors hover:text-ink" onClick={leave}>
            Sign out
          </button>
        </div>
      </div>
      <main id="main" className="bench min-w-0 px-5 py-7 lg:px-10 lg:py-9">
        <div className="mx-auto max-w-[1320px]">{children}</div>
      </main>
    </div>
  );
}
