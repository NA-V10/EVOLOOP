"use client";
import { type FormEvent, useState } from "react";
import { GrowingTree, Logo } from "@/components/art";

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
    <main className="grid min-h-screen max-lg:grid-rows-[34vh_1fr] lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <div aria-hidden className="rail relative overflow-hidden">
        <div className="absolute inset-0">
          <GrowingTree />
        </div>
      </div>
      <form onSubmit={submit} className="w-full max-w-[420px] place-self-center px-6 py-8 max-lg:self-start">
        <h1 className="flex items-center gap-3">
          <Logo />
          EvoLoop
        </h1>
        <p className="mt-2 mb-6 text-ink-2">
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
