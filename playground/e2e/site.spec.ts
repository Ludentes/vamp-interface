import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { faults } from "./faults";

// The real site, with nothing replaced, used as a visitor would.
const screens = fileURLToPath(new URL("../test-results/screens/final/", import.meta.url));
const SONG = { en: "umka-jazz-en", ru: "umka-jazz" };
const WORD = {
  en: { play: "Play", pause: "Pause", names: "Show chord names", listen: /^Listen: /, bar: /^Bar/, more: "Read more", whole: "Play the whole song", fromStart: "Play the whole song from the start", firstBar: /^Bar 1 of /, answer: "Show the answer", hideAnswer: "Hide the answer", stop: /^Pause: / },
  ru: { play: "Играть", pause: "Пауза", names: "Показать названия аккордов", listen: /^Послушать: /, bar: /^Такт/, more: "Подробнее", whole: "Играть всю песню", fromStart: "Играть всю песню с начала", firstBar: /^Такт 1 из /, answer: "Показать ответ", hideAnswer: "Скрыть ответ", stop: /^Пауза: / },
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

test("the browser tab is named in the page's language, on every page", async ({ page }) => {
  const { errors } = await visit(page, "en");
  const pages: [string, string, string][] = [
    ["/", "Music theory playground", "Теория музыки на слух"],
    ["/#/lesson/dominant", "The chord before the end | Music theory playground", "Аккорд перед концом | Теория музыки на слух"],
    [`/#/song/${SONG.en}`, "The museum wakes | Music theory playground", "Музей просыпается | Теория музыки на слух"],
    [`/#/song/${SONG.ru}`, "The museum wakes | Music theory playground", "Музей просыпается | Теория музыки на слух"],
  ];
  for (const [url, en, ru] of pages) {
    await page.goto(url);
    await expect(page).toHaveTitle(en);
    await expect(page.locator(url === "/" ? 'a[href^="#/lesson/"]' : "main h1").first()).toBeVisible();
    // Each language has its own song, and either song's address opens the one of the page's language.
    await expect(page.getByText("The song is sung in Russian.")).toHaveCount(0);
    await page.getByRole("button", { name: "Русский" }).click();
    await expect(page).toHaveTitle(ru);
    await page.getByRole("button", { name: "English" }).click();
    await expect(page).toHaveTitle(en);
  }
  expect(errors).toEqual([]);
});

for (const lang of ["en", "ru"] as const) {
  test(`the song view: every step, every version, every page of the score (${lang})`, async ({ page }) => {
    test.setTimeout(90_000);
    const { errors, shot, word } = await visit(page, lang);
    await page.goto("/");
    await expect(page.locator('a[href="#/lesson/syncopation"]')).toBeVisible();
    await shot("home");
    await page.locator(`a[href="#/song/${SONG[lang]}"]`).click();
    const play = page.locator("section[aria-labelledby=whole-song] button.rounded-full");
    await expect(play).toBeEnabled({ timeout: 20_000 });
    await page.evaluate(() => document.fonts.ready);

    await expect(page.locator(".step details[open]")).toHaveCount(0);
    await shot("song-closed");
    // Opening a step's reasons moves nothing that was on screen, and works from the keyboard.
    const reasons = page.locator(".step summary").nth(1);
    await reasons.evaluate((el) => el.scrollIntoView({ block: "center" }));
    const top = () => reasons.evaluate((el) => el.getBoundingClientRect().top);
    const before = await top();
    await reasons.focus();
    await page.keyboard.press("Enter");
    await expect(page.locator(".step details[open]")).toHaveCount(1);
    expect(Math.abs((await top()) - before)).toBeLessThan(2);
    await page.keyboard.press("Enter");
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
    await expect(versions).toHaveCount(5);
    for (const names of [false, true]) {
      if (names) await page.getByRole("button", { name: word.names }).click();
      for (let v = 0; v < 5; v++) {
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

  for (const id of ["home", "dominant", "syncopation"]) {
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
        const score = page.getByRole("group", { name: word.bar }).first();
        const paragraphs = page.locator("#more-explanation");
        const phone = page.viewportSize()!.width < 640;
        await expect(paragraphs).toBeVisible({ visible: !phone });
        // Reading starts with the score in sight: bring the first paragraph to the bottom of the window.
        await page.locator("[data-explanation] p").first().evaluate((el) => el.scrollIntoView({ block: "end" }));
        await expect(score).toBeInViewport();
        await page.evaluate(() => scrollTo(0, 0));
        for (const fault of await faults(page)) found.add(fault);
        await shot(`${id}-answer${answer + 1}`);
        if (phone) {
          await page.getByRole("button", { name: word.more }).click();
          await expect(paragraphs).toBeVisible();
          await shot(`${id}-answer${answer + 1}-more`);
        }
        await pause.click();
      } while (++answer < answers);

      await page.getByRole("group", { name: word.bar }).first().evaluate((el) => el.scrollIntoView({ block: "center" }));
      await shot(`${id}-score`, false);
      // A lesson may leave the chords out of its score; then there are no names to show.
      const names = page.getByRole("button", { name: word.names });
      if (await names.count()) {
        await names.click();
        for (const fault of await faults(page)) found.add(fault);
        await shot(`${id}-score-names`, false);
      }
      const reveal = page.getByRole("button", { name: word.answer });
      if (await reveal.count()) {
        await reveal.click();
        await expect(page.getByRole("button", { name: word.hideAnswer })).toHaveAttribute("aria-expanded", "true");
        for (const fault of await faults(page)) found.add(fault);
        await page.getByRole("button", { name: word.hideAnswer }).evaluate((el) => el.scrollIntoView({ block: "center" }));
        await shot(`${id}-check-answer`, false);
      }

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

      // "Play the whole song" from a paused lesson starts at bar 1.
      await page.goto("/");
      await page.locator(`a[href="#/lesson/${id}"]`).click();
      await expect(play).toBeEnabled({ timeout: 20_000 });
      await page.getByRole("button", { name: word.whole, exact: true }).click();
      await expect(pause).toBeVisible();
      await expect(page.getByText(word.firstBar)).toBeVisible();
      await pause.click();
      // The last step's button plays the first version, also after the last one was chosen.
      await page.locator("#answers .answer").first().click();
      const keys = page.locator(".version-key");
      await keys.last().click();
      await page.getByRole("button", { name: word.fromStart }).click();
      await expect(keys.first()).toHaveAttribute("aria-pressed", "true");
      await expect(page.getByText(word.firstBar)).toBeVisible();
      await pause.click();
      expect([...found]).toEqual([]);
      expect(errors).toEqual([]);
    });
  }
}

for (const lang of ["en", "ru"] as const) {
  test(`the credits page opens from the foot of the front page, with the licences behind it (${lang})`, async ({ page }) => {
    const { errors, shot } = await visit(page, lang);
    await page.goto("/");
    await page.locator('footer a[href="#/credits"]').click();
    await expect(page.getByText("Guide Vocal: CHiAKi (DiffSinger)")).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    await shot("credits");
    expect(await faults(page)).toEqual([]);
    const licences = await page.request.get(await page.locator("main a").last().evaluate((a: HTMLAnchorElement) => a.href));
    expect(await licences.text()).toContain("Permission is hereby granted");
    expect(errors).toEqual([]);
  });
}
