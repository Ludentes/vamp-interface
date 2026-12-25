import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

// The built page on the real server (run `pnpm build` first), as in the office.
const root = fileURLToPath(new URL("..", import.meta.url));
let server: ChildProcess;
let folder: string;
let port: number;

async function start() {
  server = spawn("python3", ["server/serve.py", "--port", String(port), "--answers", join(folder, "a.sqlite")], { cwd: root });
  await expect.poll(() => fetch(`http://127.0.0.1:${port}/api/answers`).then((r) => r.ok, () => false)).toBe(true);
}
const stop = () => new Promise((done) => (server.once("exit", done), server.kill()));
const report = () => execFileSync("python3", ["server/report.py", join(folder, "a.sqlite")], { cwd: root, encoding: "utf8" });

test.beforeEach(async ({}, info) => {
  port = 8311 + info.parallelIndex;
  folder = mkdtempSync(join(tmpdir(), "answers-"));
  await start();
});
test.afterEach(async () => {
  if (server.exitCode === null) await stop();
  rmSync(folder, { recursive: true });
});

test("a lesson's answer is saved, and one given while the server is away arrives later", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("lang", "en"));
  await page.goto(`http://127.0.0.1:${port}/#/lesson/dominant`);
  await expect(page.getByText("Your answers are saved")).toBeVisible();
  const choices = page.locator("#answers .answer");
  const [first, second] = await choices.allTextContents();
  await choices.nth(0).click();
  await expect.poll(report).toContain(`| lesson | dominant | ${first} | 1 |`);

  await stop();
  await choices.nth(1).click();
  await expect.poll(() => page.evaluate(() => localStorage.getItem("answers-waiting"))).toContain(second);
  await start();
  await page.evaluate(() => window.dispatchEvent(new Event("online")));
  await expect.poll(report).toContain(`| lesson | dominant | ${second} | 1 |`);
  expect(report()).toContain("1 person answered");
  expect(report()).not.toContain(`| ${first} |`);
});
