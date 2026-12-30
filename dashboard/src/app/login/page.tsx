"use client";
import { type FormEvent, useState } from "react";

export default function Login() {
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const answer = await fetch("/session", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ token: token.trim() }),
      });
      if (answer.ok) {
        window.location.assign("/");
        return;
      }
      setError(((await answer.json()) as { detail: string }).detail);
    } catch {
      setError("The dashboard server does not answer.");
    }
    setBusy(false);
  };
  return (
    <main className="grid min-h-screen place-items-center px-5">
      <form onSubmit={submit} className="w-full max-w-[380px] border-t-2 border-ink bg-surface px-6 py-6">
        <h1>EvoLoop</h1>
        <p className="mt-1 mb-5 text-ink-2">
          Sign in with the value of <code className="font-mono text-[13px]">EVOLOOP_API_TOKEN</code> from your .env file.
        </p>
        <label className="block text-[13px] text-ink-2" htmlFor="token">
          API token
        </label>
        <input
          id="token"
          type="password"
          autoComplete="off"
          required
          autoFocus
          className="field mt-1 w-full"
          value={token}
          onChange={(e) => setToken(e.target.value)}
          aria-invalid={error !== null}
          aria-describedby={error === null ? undefined : "problem"}
        />
        {error !== null && (
          <p id="problem" role="alert" className="mt-2">
            {error}
          </p>
        )}
        <button type="submit" className="btn btn-solid mt-4 w-full" disabled={busy}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </main>
  );
}
