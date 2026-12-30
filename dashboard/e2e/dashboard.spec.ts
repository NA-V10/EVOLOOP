import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const TOKEN = `test-token-${"x".repeat(32)}`;
const EMPTY = "http://127.0.0.1:53102";
const VIEWS = ["Evolution", "Agent lineage", "Experience", "Memory", "Learning lab", "Experiments", "Execution", "Approvals"];

async function signIn(page: Page, base = "") {
  await page.goto(`${base}/login`);
  await page.getByLabel("API token").fill(TOKEN);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Evolution" })).toBeVisible();
}

const json = async (page: Page, path: string) => (await page.request.get(`/api${path}`)).json();

/** Fails the test on script errors, content security violations and API errors. */
function watch(page: Page): string[] {
  const problems: string[] = [];
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("response", (r) => r.status() >= 400 && problems.push(`${r.status()} ${r.url()}`));
  return problems;
}

async function settled(page: Page) {
  await expect(page.getByText("Loading…")).toHaveCount(0);
  await expect(page.locator("main h1")).toBeVisible();
}

const B4 = "scripted.b4-s3";
/** Every page, with the finished study's records on it. */
const PAGES: Record<string, (page: Page) => Promise<string>> = {
  evolution: async () => `/?experiment=${B4}`,
  lineage: async (page) => {
    const { nodes } = await json(page, `/evolution/lineage?experiment_id=${B4}`);
    return `/lineage?experiment=${B4}&version=${nodes.findLast((n: { strategy: string }) => n.strategy).version_hash}`;
  },
  experience: async () => "/experience",
  "episodic memory": async () => "/memory",
  skills: async () => "/memory?type=procedural",
  "improvement memory": async () => "/memory?type=improvement",
  "learning lab": async () => `/learning?experiment=${B4}`,
  study: async (page) => {
    const studies = await json(page, "/studies");
    return `/experiments?study=${studies.find((s: { name: string }) => s.name === "scripted").plan_hash}`;
  },
  experiment: async () => `/experiments/${B4}`,
  runs: async () => "/debugger",
  run: async (page) => {
    const [run] = (await json(page, `/trajectories?experiment_id=${B4}&purpose=train&limit=1`)).items;
    return `/debugger/${run.trajectory_id}`;
  },
  approvals: async () => "/approvals",
};

test("nothing is shown without the token, and the browser never keeps it", async ({ page, context }) => {
  await page.goto("/experiments");
  await expect(page).toHaveURL(/\/login$/);
  expect((await page.request.get("/api/metrics")).status()).toBe(401);
  await page.getByLabel("API token").fill("not-the-token-but-long-enough-to-be-one");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.locator("#problem")).toBeVisible();
  await signIn(page);
  const cookies = await context.cookies();
  expect(cookies).toHaveLength(1);
  expect(cookies[0]).toMatchObject({ name: "evoloop_session", httpOnly: true, sameSite: "Strict" });
  const kept = JSON.stringify([cookies, await page.evaluate(() => [{ ...localStorage }, { ...sessionStorage }])]);
  expect(kept).not.toContain(TOKEN);
  await expect(page.getByText("nothing running")).toBeVisible(); // the page's script runs, so its buttons work
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page).toHaveURL(/\/login$/);
  expect((await page.request.get("/api/metrics")).status()).toBe(401);
});

test("the dashboard forwards no other write and no request from another site", async ({ page }) => {
  await signIn(page);
  const [candidate] = (await json(page, "/evolution/candidates?status=promoted")).items;
  const url = `/api/evolution/candidates/${candidate.candidate.candidate_id}/decision`;
  const send = (path: string, origin?: string) =>
    page.request.post(path, { data: { approve: true, note: "x" }, headers: origin === undefined ? {} : { origin } });
  expect((await send(url)).status()).toBe(403);
  expect((await send(url, "http://evil.example")).status()).toBe(403);
  expect((await send(url, "http://127.0.0.1:53102")).status()).toBe(403);
  expect((await send("/api/evolution/candidates", "http://127.0.0.1:53101")).status()).toBeGreaterThanOrEqual(404);
  expect((await send(url, "http://127.0.0.1:53101")).status()).toBe(409); // it reaches the API, which refuses it
});

for (const [scheme, width] of [
  ["light", 1440],
  ["dark", 1440],
  ["light", 390],
] as const)
  for (const [name, path] of Object.entries(PAGES))
    test(`${name}: complete, accessible and without errors (${scheme}, ${width} px)`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await page.setViewportSize({ width, height: 900 });
      await signIn(page);
      const problems = watch(page);
      await page.goto(await path(page));
      await settled(page);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
      const { violations } = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze();
      expect(violations.map((v) => `${v.id}: ${v.nodes[0]?.html} ${v.nodes[0]?.failureSummary}`)).toEqual([]);
      expect(problems).toEqual([]);
    });

test("an empty database shows how data comes to exist, and no invented number", async ({ page }) => {
  await signIn(page, EMPTY);
  const problems = watch(page);
  const text: Record<string, string> = {};
  for (const name of VIEWS) {
    await page.getByRole("navigation").getByRole("link", { name }).click();
    await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
    await settled(page);
    text[name] = await page.locator("main").innerText();
  }
  for (const [name, start] of [
    ["Evolution", "No experiment has run yet"],
    ["Agent lineage", "No agent version is registered"],
    ["Experience", "No recurring pattern"],
    ["Memory", "No episodic memory"],
    ["Learning lab", "No learning policy yet"],
    ["Experiments", "No study has run yet"],
    ["Execution", "No run matches"],
    ["Approvals", "Nothing is waiting"],
  ] as const)
    expect(text[name]).toContain(start);
  expect(Object.values(text).join("\n")).not.toMatch(/[1-9]\d*(\.\d+)?\s?%|\$\d*\.?\d*[1-9]/);
  expect(problems).toEqual([]);
});

test("the study comparison shows the report's own numbers", async ({ page }) => {
  await signIn(page);
  const study = (await json(page, "/studies")).find((s: { name: string }) => s.name === "scripted");
  const { report } = await json(page, `/studies/${study.plan_hash}/report`);
  await page.goto(`/experiments?study=${study.plan_hash}`);
  const table = page.getByRole("region", { name: "Tests" });
  await expect(table.locator("tbody tr")).toHaveCount(report.contrasts.length);
  for (const c of report.contrasts) {
    const row = table.locator("tbody tr").filter({ hasText: `${c.treatment} − ${c.control}` });
    const estimate = `${Math.abs(100 * c.delta_P.estimate).toFixed(1).replace(/\.0$/, "")}`;
    await expect(row).toContainText(estimate);
    await expect(row).toContainText((c.p_holm ?? c.p_permutation).toFixed(4));
  }
  await expect(page.getByText("It is not evidence for or against any hypothesis.")).toBeVisible();
});

test("a run can be followed step by step, and a link to an event opens it", async ({ page }) => {
  await signIn(page);
  const [run] = (await json(page, "/trajectories?experiment_id=scripted.b4-s3&purpose=train&limit=1")).items;
  const { items } = await json(page, `/trajectories/${run.trajectory_id}/events?limit=500`);
  const edit = items.find((e: { type: string }) => e.type === "tool_selected");
  await page.goto(`/debugger/${run.trajectory_id}#e${edit.seq + 1}`);
  const step = page.locator(`#step-${edit.seq}`);
  await expect(step.getByRole("button")).toHaveAttribute("aria-expanded", "true");
  await expect(step).toContainText(`${edit.seq + 1}. tool invoked`);
  await step.getByRole("button").click();
  await expect(step.getByRole("button")).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByRole("heading", { name: "Final patch" })).toBeVisible();
});

test("test results of an open study are withheld, with the reason", async ({ page }) => {
  await signIn(page);
  await page.goto("/debugger?purpose=test_eval&experiment=approval-one.b4-s3");
  await expect(page.getByText("No run matches")).toBeVisible();
  const study = (await json(page, "/studies")).find((s: { name: string }) => s.name === "scripted");
  expect(study.completed).toBe(study.planned);
});

for (const [name, button, verdict] of [
  ["approval-one", "Approve for evaluation", "approved"],
  ["approval-two", "Deny", "denied"],
] as const)
  test(`a waiting change is ${verdict} in the browser and its experiment goes on`, async ({ page }) => {
    await signIn(page);
    await page.goto(`/experiments/${name}.b4-s3`);
    await expect(page.getByText("Test results are withheld")).toBeVisible();
    await page.getByRole("link", { name: "this high-risk change" }).click();
    const decide = page.getByRole("button", { name: button });
    await expect(decide).toBeDisabled(); // a decision needs a reason
    await page.getByLabel("Reason").fill(`checked by the browser test: ${verdict}`);
    await decide.click();
    await expect(page.getByRole("heading", { name: "Your decision" })).toHaveCount(0);
    await expect(page.getByText(`checked by the browser test: ${verdict}`)).toBeVisible();
    const measured = page.getByRole("region", { name: "Paired runs" });
    // the page updates by itself while the experiment goes on
    if (verdict === "approved") await expect(measured).toBeVisible({ timeout: 30_000 });
    await page.goto(`/experiments/${name}.b4-s3`);
    await expect(page.getByRole("region", { name: /every test task/ })).toBeVisible({ timeout: 30_000 });
    if (verdict === "denied") {
      await page.goBack();
      await expect(page.getByText("Not evaluated")).toBeVisible();
    }
  });
