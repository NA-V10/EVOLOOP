/**
 * Runs an event stream only while the tab is visible. A browser allows six connections to one host over all of its
 * tabs, so streams of hidden tabs would block every request of a seventh.
 */
export function whileVisible(open: () => EventSource): () => void {
  let source: EventSource | null = null;
  const sync = () => {
    if (document.visibilityState === "visible") source ??= open();
    else {
      source?.close();
      source = null;
    }
  };
  sync();
  document.addEventListener("visibilitychange", sync);
  return () => {
    document.removeEventListener("visibilitychange", sync);
    source?.close();
  };
}
