"use client";
import { usePathname, useSearchParams } from "next/navigation";
import { useCallback } from "react";

/** View state that belongs in the address bar, so a view can be linked to and the back button works. */
export function useParam(name: string): [string, (value: string) => void] {
  const search = useSearchParams();
  const path = usePathname();
  const set = useCallback(
    (value: string) => {
      const next = new URLSearchParams(window.location.search);
      if (value === "") next.delete(name);
      else next.set(name, value);
      const text = next.toString();
      window.history.replaceState(null, "", text === "" ? path : `${path}?${text}`);
    },
    [name, path],
  );
  return [search.get(name) ?? "", set];
}
