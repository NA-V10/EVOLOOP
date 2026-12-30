import { defineConfig } from "@playwright/test";

/**
 * Browser tests on throwaway databases (tests/dashboard_demo.py; needs Postgres from docker compose) and a production
 * build: run `npm run build` first. Port 53101 shows a finished scripted study, port 53102 an empty database.
 */
const python = process.platform === "win32" ? ".venv\\Scripts\\python.exe" : ".venv/bin/python";
const dashboard = (port: number, api: number) => ({
  command: `npx next start -H 127.0.0.1 -p ${port}`,
  url: `http://127.0.0.1:${port}/login`,
  env: { EVOLOOP_API_URL: `http://127.0.0.1:${api}` },
  reuseExistingServer: true,
});

export default defineConfig({
  testDir: "e2e",
  testMatch: "*.spec.ts",
  fullyParallel: true,
  workers: 3,
  forbidOnly: true,
  timeout: 45_000,
  expect: { timeout: 15_000 },
  use: { baseURL: "http://127.0.0.1:53101", viewport: { width: 1440, height: 900 }, trace: "off" },
  webServer: [
    {
      command: `${python} -m tests.dashboard_demo`,
      cwd: "..",
      url: "http://127.0.0.1:58101/api/session",
      timeout: 180_000,
      // its approvals can be decided only once, so every test run needs a new study
      reuseExistingServer: process.env.EVOLOOP_DEMO_RUNNING === "1",
    },
    dashboard(53101, 58101),
    dashboard(53102, 58102),
  ],
});
