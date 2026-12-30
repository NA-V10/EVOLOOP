import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import type { ReactNode } from "react";
import { Shell } from "@/components/shell";
import { LiveProvider } from "@/lib/live";
import { COOKIE, tokenOf } from "@/lib/server";

export default async function Lab({ children }: { children: ReactNode }) {
  if (tokenOf((await cookies()).get(COOKIE)?.value) === null) redirect("/login");
  return (
    <LiveProvider>
      <Shell>{children}</Shell>
    </LiveProvider>
  );
}
