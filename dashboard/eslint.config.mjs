import next from "eslint-config-next/core-web-vitals";
import ts from "eslint-config-next/typescript";

const config = [
  ...next,
  ...ts,
  {
    // signing in and out loads the page anew on purpose: nothing of the old session stays in memory
    files: ["src/app/login/page.tsx", "src/lib/api.ts"],
    rules: { "@next/next/no-location-assign-relative-destination": "off" },
  },
  { ignores: [".next/**", "next-env.d.ts", "src/lib/api-types.ts"] },
];
export default config;
