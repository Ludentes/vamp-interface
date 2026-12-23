import { mkdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { faults } from "./faults";

// The real song in public/songs/test-jazz with the test lesson: the real lessons come later.
const lesson = readFileSync(new URL("../src/test/fixtures/lesson-dominant.json", import.meta.url), "utf8");
// Under the git-ignored output folder; copy by hand what a report should keep.
const screens = fileURLToPath(new URL("../test-results/screens/", import.meta.url));

interface Started {
  source: AudioBufferSourceNode;
  when: number;
  offset: number;
}

async function prepare(page: Page, lang: "en" | "ru") {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(`${m.text()} ${m.location().url}`));
  await page.route("**/lessons/index.json", (r) => r.fulfill({ json: ["dominant"] }));
  await page.route("**/lessons/dominant.json", (r) => r.fulfill({ body: lesson, contentType: "application/json" }));
  await page.addInitScript((lang) => {
    localStorage.setItem("lang", lang);
    // Note what every source is told, to work out where the sound really is.
    const started: unknown[] = [];
    Object.assign(window, { started });
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (when = 0, offset = 0) {
      started.push({ source: this, when, offset });
      start.call(this, when, offset);
    };
  }, lang);
  return errors;
}

/** Seconds into the file, as the audio nodes have it and as the player says. */
const positions = (page: Page) =>
  page.evaluate(() => {
    const { started, playgroundEngine } = window as unknown as {
      started: Started[];
      playgroundEngine: { state: { positionQ: number; status: string } };
    };
    const { source, when, offset } = started.at(-1)!;
    const clock = source.context.currentTime;
    let file = offset + Math.max(0, clock - when);
    if (source.loop && file >= source.loopEnd) {
      file = source.loopStart + ((file - source.loopStart) % (source.loopEnd - source.loopStart));
    }
    return {
      file,
      said: playgroundEngine.state.positionQ * 0.5, // 120 bpm
      clock,
      sources: started.length,
      status: playgroundEngine.state.status,
    };
  });

async function noSidewaysScroll(page: Page) {
  const wide = await page.evaluate(() => {
    const root = document.documentElement;
    const over = root.scrollWidth - root.clientWidth;
    if (over <= 0) return "";
    const culprits = [...document.querySelectorAll("body *")]
      .filter((e) => e.getBoundingClientRect().right > root.clientWidth + 0.5)
      .slice(-6)
      .map((e) => `${e.tagName}.${e.className} "${e.textContent?.slice(0, 30)}" ${e.getBoundingClientRect().right}`);
    return `${over}px: ${culprits.join(" | ")}`;
  });
  expect(wide, "sideways scroll").toBe("");
}

for (const lang of ["en", "ru"] as const) {
  test(`a lesson from question to song view (${lang})`, async ({ page }, info) => {
    const errors = await prepare(page, lang);
    const width = page.viewportSize()!.width;
    mkdirSync(screens, { recursive: true });
    const shot = (name: string) => page.screenshot({ path: `${screens}${name}-${lang}-${width}.png`, fullPage: true, animations: "disabled" });
    const word = {
      en: { play: "Play", pause: "Pause", version: "Version", explained: /Only one thing differs/ },
      ru: { play: "Играть", pause: "Пауза", version: "Вариант", explained: /Отличается только одно/ },
    }[lang];

    await page.goto("/");
    await noSidewaysScroll(page);
    await shot("home");
    await page.locator('a[href="#/lesson/dominant"]').click();

    const play = page.getByRole("button", { name: word.play, exact: true });
    await expect(play).toBeEnabled({ timeout: 20_000 });
    await expect(page.getByText(word.explained)).toHaveCount(0);
    await noSidewaysScroll(page);
    await shot("lesson-before");

    await play.click();
    await page.waitForTimeout(1200);
    const before = await positions(page);
    expect(before.status).toBe("playing");
    expect(Math.abs(before.file - before.said)).toBeLessThan(0.02);
    await page.getByRole("button", { name: new RegExp(`^${word.version} B`) }).click();
    await page.waitForTimeout(300);
    const after = await positions(page);
    expect(after.sources, "switching restarts nothing").toBe(before.sources);
    expect(Math.abs(after.file - after.said)).toBeLessThan(0.02);
    // The position moved on by exactly the time that passed (the focus loop is 8 s long).
    const drift = (((after.said - before.said - (after.clock - before.clock)) % 8) + 8) % 8;
    expect(Math.min(drift, 8 - drift)).toBeLessThan(0.02);
    info.annotations.push({ type: "position error s", description: String(after.file - after.said) });

    await page.locator("#answers button").nth(1).click();
    await expect(page.getByText(word.explained)).toBeVisible();
    await expect(page.locator("[data-changed]").first()).toBeVisible();
    await noSidewaysScroll(page);
    await page.getByRole("button", { name: word.pause }).click();
    await page.evaluate(() => window.scrollTo(0, 0));
    await shot("lesson-after");
    await page.locator("[data-testid=now]").evaluate((el) => el.scrollIntoView({ block: "center" }));
    // The version keys stay in reach beside the score.
    await expect(page.getByRole("button", { name: new RegExp(`^${word.version} A`) })).toBeInViewport();
    await page.screenshot({ path: `${screens}lesson-score-${lang}-${width}.png`, animations: "disabled" });

    // Change it yourself, then on to the song.
    await page.locator("[aria-labelledby=change-question] button").first().click();
    await noSidewaysScroll(page);
    await page.locator('a[href="#/song/test-jazz"]').click();
    await expect(page.locator(".step button").first()).toBeVisible();
    await expect(play).toBeEnabled({ timeout: 20_000 });
    // The step files decode in this browser.
    const length = await page
      .locator("audio")
      .first()
      .evaluate(
        (a: HTMLAudioElement) =>
          new Promise<number>((resolve, reject) => {
            a.onloadedmetadata = () => resolve(a.duration);
            a.onerror = () => reject(new Error("cannot play"));
            a.load();
          }),
      );
    expect(length).toBeGreaterThan(70);
    // The step's own button plays it.
    await page.locator(".step button").first().click();
    await expect.poll(() => page.locator("audio").first().evaluate((a: HTMLAudioElement) => a.currentTime)).toBeGreaterThan(0.2);
    await page.locator(".step button").first().click();
    for (const summary of await page.locator(".step summary").all()) await summary.click();
    await noSidewaysScroll(page);
    await shot("song");

    expect(errors).toEqual([]);
  });
}

test("three versions: every label stays inside its key (ru)", async ({ page }) => {
  await prepare(page, "ru");
  const three = JSON.parse(lesson);
  three.variants = ["original", "dominant-iv", "third"];
  delete three.labels;
  const song = JSON.parse(readFileSync(new URL("../public/songs/test-jazz/song.json", import.meta.url), "utf8"));
  song.variants.push({ ...song.variants[1], id: "third" });
  await page.route("**/lessons/dominant.json", (r) => r.fulfill({ json: three }));
  await page.route("**/songs/test-jazz/song.json", (r) => r.fulfill({ json: song }));
  await page.goto("/#/lesson/dominant");
  await page.getByRole("button", { name: "Сразу к объяснению" }).click({ timeout: 20_000 });
  const margins = await page.locator(".version-key").evaluateAll((keys) =>
    keys.map((key) => {
      const outer = key.getBoundingClientRect();
      const words = document.createRange();
      words.selectNodeContents(key.lastElementChild!);
      return Math.min(...[...words.getClientRects()].map((r) => Math.min(r.left - outer.left, outer.right - r.right)));
    }),
  );
  expect(margins).toHaveLength(3);
  for (const margin of margins) expect(margin).toBeGreaterThanOrEqual(4);
  await noSidewaysScroll(page);
  await page.screenshot({ path: `${screens}three-ru-${page.viewportSize()!.width}.png`, animations: "disabled" });
});

// The exporter has three words for a pull and one for a stop. Every chord block of the test song is given each in turn.
for (const lang of ["en", "ru"] as const) {
  test(`all pull and stop labels fit their blocks (${lang})`, async ({ page }) => {
    await prepare(page, lang);
    const labels = [
      { en: "pull", ru: "тянет" },
      { en: "pull home", ru: "тянет домой" },
      { en: "pull elsewhere", ru: "тянет в сторону" },
      { en: "stop", ru: "остановка" },
    ];
    const song = JSON.parse(readFileSync(new URL("../public/songs/test-jazz/song.json", import.meta.url), "utf8"));
    for (const label of labels) {
      const same = structuredClone(song);
      for (const variant of same.variants) for (const chord of variant.chords) chord.plain = label;
      await page.unroute("**/songs/test-jazz/song.json");
      await page.route("**/songs/test-jazz/song.json", (r) => r.fulfill({ json: same }));
      await page.goto("about:blank");
      await page.goto("/#/song/test-jazz");
      await expect(page.locator("[data-label]").first()).toHaveText(new RegExp(`${label[lang]}$`), { timeout: 20_000 });
      await page.evaluate(() => document.fonts.ready);
      expect((await faults(page)).filter((f) => f.includes("chord")), label[lang]).toEqual([]);
    }
  });
}

