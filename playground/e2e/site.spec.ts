import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { faults } from "./faults";

// The real site, with nothing replaced, used as a visitor would.
const screens = fileURLToPath(new URL("../test-results/screens/final/", import.meta.url));
const SONG = "umka-jazz";
const WORD = {
  en: { play: "Play", pause: "Pause", names: "Show chord names", listen: /^Listen: /, stop: /^Pause: / },
  ru: { play: "Играть", pause: "Пауза", names: "Показать названия аккордов", listen: /^Послушать: /, stop: /^Пауза: / },
};

async function visit(page: Page, lang: "en" | "ru") {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(`${m.text()} ${m.location().url}`));
  await page.addInitScript((lang) => localStorage.setItem("lang", lang), lang);
  mkdirSync(screens, { recursive: true });
  const shot = (name: string, fullPage = true) =>
    page.screenshot({
      path: `${screens}${name}-${lang}-${page.viewportSize()!.width}.png`,
      fullPage,
      animations: "disabled",
    });
  return { errors, shot, word: WORD[lang] };
}

/** Every four-bar page of the score, as the whole song moves under it. */
async function everyPage(page: Page, found: Set<string>) {
  for (let q = 0; q < 144; q += 16) {
    await page.evaluate((q) => {
      (window as unknown as { playgroundEngine: { seek(q: number): void } }).playgroundEngine.seek(q);
    }, q);
    await page.waitForTimeout(50);
    for (const fault of await faults(page)) found.add(fault);
  }
}

for (const lang of ["en", "ru"] as const) {
  test(`the song view: every step, every version, every page of the score (${lang})`, async ({ page }) => {
    test.setTimeout(90_000);
    const { errors, shot, word } = await visit(page, lang);
    await page.goto("/");
    await expect(page.locator('a[href="#/lesson/syncopation"]')).toBeVisible();
    await shot("home");
    await page.locator(`a[href="#/song/${SONG}"]`).click();
    const play = page.locator("section[aria-labelledby=whole-song] button.rounded-full");
    await expect(play).toBeEnabled({ timeout: 20_000 });
    await page.evaluate(() => document.fonts.ready);

    for (const summary of await page.locator(".step summary").all()) await summary.click();
    const listen = page.locator(".step").getByRole("button", { name: word.listen });
    const steps = await listen.count();
    expect(steps).toBeGreaterThanOrEqual(6);
    for (let i = 0; i < steps; i++) {
      await expect(listen).toHaveCount(steps); // all stopped
      await page.locator(".step button").nth(i).click();
      const playing = page.locator("audio").nth(i);
      await expect
        .poll(() => playing.evaluate((a: HTMLAudioElement) => a.currentTime), { message: await playing.getAttribute("src") as string })
        .toBeGreaterThan(0.1);
      expect(await page.evaluate(() => [...document.querySelectorAll("audio")].filter((a) => !a.paused).length)).toBe(1);
      await page.getByRole("button", { name: word.stop }).click();
    }
    await expect(page.locator(".step [role=alert]")).toHaveCount(0);

    const found = new Set<string>();
    const versions = page.locator(".version-key");
    await expect(versions).toHaveCount(4);
    for (const names of [false, true]) {
      if (names) await page.getByRole("button", { name: word.names }).click();
      for (let v = 0; v < 4; v++) {
        await versions.nth(v).click();
        await everyPage(page, found);
      }
    }
    await versions.nth(0).click();
    await shot("song");
    await page.evaluate(() => {
      (window as unknown as { playgroundEngine: { seek(q: number): void } }).playgroundEngine.seek(32);
    });
    await page.locator("[data-testid=now]").evaluate((el) => el.scrollIntoView());
    await shot("song-score", false);

    await play.click();
    await expect(page.getByRole("button", { name: word.pause, exact: true })).toBeVisible();
    await page.getByRole("button", { name: word.pause, exact: true }).click();
    expect([...found]).toEqual([]);
    expect(errors).toEqual([]);
  });

  for (const id of ["dominant", "syncopation"]) {
    test(`the ${id} lesson: every answer, the score and Try it yourself (${lang})`, async ({ page }) => {
      test.setTimeout(90_000);
      const { errors, shot, word } = await visit(page, lang);
      const found = new Set<string>();
      const play = page.getByRole("button", { name: word.play, exact: true });
      const pause = page.getByRole("button", { name: word.pause, exact: true });
      let answers = 0;
      let answer = 0;
      do {
        await page.goto("/");
        await page.locator(`a[href="#/lesson/${id}"]`).click();
        await expect(play).toBeEnabled({ timeout: 20_000 });
        await page.evaluate(() => document.fonts.ready);
        if (answer === 0) {
          for (const fault of await faults(page)) found.add(fault);
          await shot(`${id}-before`);
        }
        const choices = page.locator("#answers .answer");
        answers = await choices.count();
        await play.click();
        await choices.nth(answer).click();
        await expect(page.locator("#change-question")).toBeVisible();
        for (const fault of await faults(page)) found.add(fault);
        await shot(`${id}-answer${answer + 1}`);
        await pause.click();
      } while (++answer < answers);

      await page.locator("[data-testid=now]").evaluate((el) => el.scrollIntoView({ block: "center" }));
      await shot(`${id}-score`, false);
      await page.getByRole("button", { name: word.names }).click();
      for (const fault of await faults(page)) found.add(fault);
      await shot(`${id}-score-names`, false);

      const tries = page.locator("[aria-labelledby=change-question] button");
      const count = await tries.count();
      expect(count).toBeGreaterThanOrEqual(2);
      for (let v = 0; v < count; v++) {
        await tries.nth(v).click();
        await expect(tries.nth(v)).toHaveAttribute("aria-pressed", "true");
        await expect(pause).toBeVisible();
        await everyPage(page, found);
      }
      await pause.click();
      expect([...found]).toEqual([]);
      expect(errors).toEqual([]);
    });
  }
}
