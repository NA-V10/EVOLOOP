"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { type ReactNode, useState } from "react";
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
  const pending = state?.pending_approvals ?? 0;
  const leave = async () => {
    await fetch("/session", { method: "DELETE" });
    // a full load, so that nothing already shown stays in this tab's memory
    window.location.replace("/login");
  };
  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[208px_minmax(0,1fr)]">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-20 focus:bg-surface focus:p-2">
        Skip to content
      </a>
      <div className="border-rule-strong max-lg:border-b lg:sticky lg:top-0 lg:flex lg:h-screen lg:flex-col lg:border-r">
        <div className="flex items-center justify-between px-5 py-4">
          <Link href="/" className="text-[17px] font-semibold tracking-[-0.01em]">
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
          <ul>
            {VIEWS.map(([href, name]) => {
              const here = href === "/" ? path === "/" : path.startsWith(href);
              return (
                <li key={href}>
                  <Link
                    href={href}
                    aria-current={here ? "page" : undefined}
                    onClick={() => setOpen(false)}
                    className={`flex items-center justify-between border-l-[3px] px-[17px] py-1.5 hover:bg-sunk ${
                      here ? "border-ink font-semibold" : "border-transparent"
                    }`}
                  >
                    {name}
                    {href === "/approvals" && pending > 0 && (
                      <span className="text-[13px] font-medium" aria-label={`${pending} waiting`}>
                        <Mark kind="warning" />
                        {pending}
                      </span>
                    )}
                  </Link>
                </li>
              );
            })}
          </ul>
        </nav>
        <div className="flex justify-between gap-4 px-5 py-3 text-[13px] text-ink-2 lg:flex-col lg:gap-2 lg:py-5" aria-live="polite">
          <LiveStrip />
          <button type="button" className="w-fit underline underline-offset-3" onClick={leave}>
            Sign out
          </button>
        </div>
      </div>
      <main id="main" className="min-w-0 px-5 py-7 lg:px-9">
        <div className="mx-auto max-w-[1320px]">{children}</div>
      </main>
    </div>
  );
}
