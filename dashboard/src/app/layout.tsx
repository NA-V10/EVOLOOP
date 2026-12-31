import type { Metadata } from "next";
import { headers } from "next/headers";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = { title: { default: "EvoLoop", template: "%s · EvoLoop" }, robots: "noindex" };

export default async function Root({ children }: { children: ReactNode }) {
  await headers(); // every page is rendered per request: its scripts carry that request's nonce
  return (
    <html lang="en" data-scroll-behavior="smooth">
      <body>{children}</body>
    </html>
  );
}
