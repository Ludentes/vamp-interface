import { mkdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import type { Lesson } from "../src/types";

// Every published lesson with its real songs: opens, plays, switches, explains, answers. Needs the exported audio.
const read = (file: string) => JSON.parse(readFileSync(new URL(`../public/lessons/${file}.json`, import.meta.url), "utf8"));
const ids: string[] = read("index");
const screens = fileURLToPath(new URL("../test-results/screens/", import.meta.url));
const WORD = {
  en: { play: "Play", pause: "Pause", answer: "Show the answer" },
  ru: { play: "Играть", pause: "Пауза", answer: "Показать ответ" },
};

for (const lang of ["en", "ru"] as const) {
  test(`the front page lists all lessons (${lang})`, async ({ page }) => {
    mkdirSync(screens, { recursive: true });
    await page.addInitScript((l) => localStorage.setItem("lang", l), lang);
    await page.goto("/");
    await expect(page.locator('a[href^="#/lesson/"]')).toHaveCount(ids.length);
    await page.screenshot({ path: `${screens}real-home-${lang}-${page.viewportSize()!.width}.png`, fullPage: true });
  });

  for (const id of ids) {
    test(`${id} (${lang})`, async ({ page }) => {
      const lesson: Lesson = read(id);
      const word = WORD[lang];
      const width = page.viewportSize()!.width;
      const errors: string[] = [];
      page.on("pageerror", (e) => errors.push(e.message));
      page.on("console", (m) => m.type() === "error" && errors.push(`${m.text()} ${m.location().url}`));
      await page.addInitScript((l) => localStorage.setItem("lang", l), lang);
      await page.goto(`/#/lesson/${id}`);

      const play = page.getByRole("button", { name: word.play, exact: true });
      await expect(play).toBeEnabled({ timeout: 20_000 });
      await play.click();
      const status = () => page.evaluate(() => (window as never as { playgroundEngine: { state: { status: string } } }).playgroundEngine.state.status);
      for (let i = lesson.variants.length - 1; i >= 0; i--) {
        await page.locator(".version-key", { hasText: "ABC"[i] }).click();
        expect(await status()).toBe("playing");
      }

      const answers = page.locator("#answers button");
      await answers.first().click();
      await expect(page.getByText(lesson.choices[0].reply![lang])).toBeVisible();
      await expect(page.getByText(lesson.explanation[0].text[lang])).toBeVisible();
      await expect(page.getByText(lesson.labels![0][lang]).first()).toBeVisible();
      await page.getByRole("button", { name: word.pause }).click();
      await page.getByText(word.answer).click();
      await expect(page.getByText(lesson.check_answer![lang])).toBeVisible();

      const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(over, "sideways scroll").toBeLessThanOrEqual(0);
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({ path: `${screens}real-${id}-${lang}-${width}.png`, fullPage: true, animations: "disabled" });
      expect(errors).toEqual([]);
    });
  }
}
