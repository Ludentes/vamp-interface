import { mkdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

// "Under the hood" with its real sound: needs the exported audio (pipeline/export_hood.py).
const page1 = JSON.parse(readFileSync(new URL("../public/hood/words.json", import.meta.url), "utf8"));
const screens = fileURLToPath(new URL("../test-results/screens/", import.meta.url));
const WORD = {
  en: { hood: "Under the hood", first: "Where do the words live?", play: "Play", word: "Play just the word", list: "The switched-off heads as a list", show: "Show the answer" },
  ru: { hood: "Под капотом", first: "Где живут слова?", play: "Играть", word: "Только это слово", list: "Выключенные головы списком", show: "Показать ответ" },
};

for (const lang of ["en", "ru"] as const) {
  test(`the way from the front page through page 1 (${lang})`, async ({ page }) => {
    mkdirSync(screens, { recursive: true });
    const t = WORD[lang];
    const width = page.viewportSize()!.width;
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(`${m.text()} ${m.location().url}`));
    const fits = async () =>
      expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), "sideways scroll").toBeLessThanOrEqual(0);
    const shot = async (name: string) => {
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({ path: `${screens}hood-${name}-${lang}-${width}.png`, fullPage: true, animations: "disabled" });
    };
    await page.addInitScript((l) => localStorage.setItem("lang", l), lang);
    await page.goto("/");
    await page.getByRole("link", { name: t.hood }).click();

    // The word alone: starts at the word and stops by itself after it.
    await page.getByRole("button", { name: t.word }).click();
    const clip = page.locator("audio").last();
    // The first moment heard must lie at the word, not at the start of the song.
    const first = await clip.evaluate(
      (a: HTMLAudioElement) =>
        new Promise<number>((done) => {
          const look = () => (!a.paused && a.readyState > 2 ? done(a.currentTime) : requestAnimationFrame(look));
          look();
        }),
    );
    expect(first).toBeGreaterThan(3.9);
    expect(first).toBeLessThan(4.7);
    await expect.poll(() => clip.evaluate((a: HTMLAudioElement) => a.paused)).toBe(true);
    const end = await clip.evaluate((a: HTMLAudioElement) => a.currentTime);
    expect(end).toBeGreaterThanOrEqual(5.29);
    expect(end).toBeLessThan(5.6);
    await fits();
    await shot("start");

    await page.getByRole("link", { name: t.first }).click();
    const play = page.getByRole("button", { name: t.play, exact: true });
    await expect(play).toBeEnabled({ timeout: 20_000 });
    await shot("words-before");
    await play.click();
    await page.keyboard.press("2");
    await expect(page.locator(".version-key").nth(1)).toHaveAttribute("aria-pressed", "true");

    await page.locator("#answers button").first().click();
    await expect(page.getByText(page1.reveal[1][lang])).toBeVisible();
    await expect(page.locator(".head-map [data-off]")).toHaveCount(7);
    await page.getByText(t.list).click();
    await page.getByRole("button", { name: t.show }).click();
    await expect(page.getByText(page1.check_answer[lang])).toBeVisible();

    // A tap on the map is answered on the screen, also on a phone, where the list stands below it.
    const map = page.locator(".head-map");
    await map.evaluate((m) => window.scrollTo(0, m.getBoundingClientRect().top + window.scrollY - document.querySelector(".deck")!.clientHeight - 8));
    await map.getByRole("button").nth(3 * 16 + 10).click();
    await expect(page.locator(".head-now")).toBeInViewport({ ratio: 0.99 });
    await page.screenshot({ path: `${screens}hood-map-${lang}-${width}.png` });

    // The arrows walk in the map and do not move the music.
    const engine = () => page.evaluate(() => (window as never as { playgroundEngine: { state: { positionQ: number } } }).playgroundEngine.state.positionQ);
    await page.locator('.head-map button[aria-pressed="true"]').focus();
    const before = await engine();
    await page.keyboard.press("ArrowLeft");
    expect(Math.abs((await engine()) - before)).toBeLessThan(1);
    await expect(page.locator(".head-map button:focus")).toHaveAttribute("aria-pressed", "true");
    await fits();
    await shot("words");
    expect(errors).toEqual([]);
  });
}
