import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import { faults } from "./faults";

// The built page on the real server (run `pnpm build` first), as in the office.
const root = fileURLToPath(new URL("..", import.meta.url));
// Each worker has its own server, port and answers file.
test.describe.configure({ mode: "parallel" });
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
  await expect.poll(report).toContain(`| dominant | en | ${first} | 1 |`);

  await stop();
  await choices.nth(1).click();
  await expect.poll(() => page.evaluate(() => localStorage.getItem("answers-waiting"))).toContain(second);
  await start();
  await page.evaluate(() => window.dispatchEvent(new Event("online")));
  await expect.poll(report).toContain(`| dominant | en | ${second} | 1 |`);
  expect(report()).toContain("1 person answered");
  expect(report()).not.toContain(`| ${first} |`);

  // A place in the song: the bar the lesson starts on, not the start of the file.
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await page.getByRole("button", { name: "Something sounds wrong" }).click();
  await page.getByRole("button", { name: "Wrong word" }).click();
  await expect(page.getByText("the place is noted")).toBeVisible();
  await expect.poll(report).toMatch(/\| song\/umka-jazz-en \| original \| [01]:\d\d \| 1 \| word 1 \|/);
  expect(await faults(page)).toEqual([]);

  await page.goto(`http://127.0.0.1:${port}/#/song/umka-jazz-en`);
  await page.getByRole("button", { name: /^Listen: / }).first().click();
  await page.getByRole("button", { name: "Something sounds wrong" }).first().click();
  expect(await faults(page)).toEqual([]);
  await page.getByRole("button", { name: "It trembles" }).click();
  await expect.poll(report).toMatch(/\| songs\/umka-jazz-en\/steps\/\w+\.m4a \|/);
});

const WORDS = {
  en: { choose: "Help us choose", device: "Headphones", a: "Version A", b: "Version B", better: "A is better", next: "Next", finish: "Finish", none: "None of these", play: "Play", thanks: /^Thank you!/ },
  ru: { choose: "Помогите нам выбрать", device: "В наушниках", a: "Вариант A", b: "Вариант B", better: "Лучше A", next: "Дальше", finish: "Готово", none: "Ничего из этого", play: "Играть", thanks: /^Спасибо!/ },
};

for (const lang of ["en", "ru"] as const) {
  test(`a round of blind questions, from the front page to the report (${lang})`, async ({ page }, info) => {
    test.skip(!existsSync(join(root, "dist/choose/index.json")), "no excerpts: run playground.pipeline.make_choose, then pnpm build");
    test.setTimeout(90_000);
    const w = WORDS[lang];
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    const button = (name: string) => page.getByRole("button", { name, exact: true });
    const screens = join(root, "test-results/screens/choose");
    mkdirSync(screens, { recursive: true });
    const shot = (name: string) => page.screenshot({ path: join(screens, `${name}-${lang}-${info.project.name}.png`), fullPage: true });
    const time = () => page.evaluate(() => [...document.querySelectorAll("audio")].map((a) => [a.paused, a.currentTime] as const));

    await page.addInitScript((lang) => localStorage.setItem("lang", lang), lang);
    await page.goto(`http://127.0.0.1:${port}/`);
    await shot("home");
    await page.getByRole("link", { name: w.choose }).click();
    await shot("start");
    await button(w.device).click();
    for (let i = 0; i < 6; i++) {
      const pair = await button(w.a).isVisible();
      const answer = button(pair ? w.better : w.none);
      await expect(answer).toBeDisabled();
      if (pair) {
        await button(w.a).click();
        await page.waitForTimeout(3600);
        await expect(answer).toBeDisabled();
        await button(w.b).click();
        // The other one carries on where this one was, and only one sounds.
        const [a, b] = await time();
        expect(a[0]).toBe(true);
        expect(b[0]).toBe(false);
        expect(b[1]).toBeGreaterThan(3);
      } else {
        await button(w.play).click();
      }
      await expect(answer).toBeEnabled({ timeout: 8000 });
      await answer.click();
      expect(await faults(page)).toEqual([]);
      if (i < 2) await shot(pair ? "pair" : "genre");
      await button(i === 5 ? w.finish : w.next).click();
    }
    await expect(page.getByText(w.thanks)).toBeVisible();
    await shot("done");
    await expect.poll(report).toMatch(/Which genre do you hear[^]*none [12]/);
    // Always "A": the repeat has its sides swapped, so the same person did not keep to one recording.
    expect(report()).toMatch(/\| 0 of 1 \|/);
    expect(report()).not.toContain("does not know");
    expect(errors).toEqual([]);
  });
}

test("a recording that does not load stops the other one, and an outside pause is seen", async ({ page }) => {
  test.skip(!existsSync(join(root, "dist/choose/index.json")), "no excerpts");
  await page.addInitScript(() => localStorage.setItem("lang", "en"));
  await page.goto(`http://127.0.0.1:${port}/#/choose`);
  await page.getByRole("button", { name: "Headphones" }).click();
  await page.getByRole("button", { name: "Version A" }).click();
  await page.evaluate(() => document.querySelector("audio")!.pause());
  await expect(page.getByRole("button", { name: "Play", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Version A" }).click();
  const blocked = await page.evaluate(() => {
    const second = document.querySelectorAll("audio")[1];
    second.src = "choose/missing.m4a";
    return second.src;
  });
  expect(blocked).toContain("missing");
  await expect(page.getByRole("alert")).toBeVisible();
  expect(await page.evaluate(() => [...document.querySelectorAll("audio")].every((a) => a.paused))).toBe(true);
  await page.getByRole("button", { name: "Next" }).click();
  await expect(page.getByText("Question 2 of 6")).toBeVisible();
});
