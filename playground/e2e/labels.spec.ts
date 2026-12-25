import { expect, test } from "@playwright/test";

// A chord's word may take two lines, but only between words: a letter alone on the second line is not readable.
for (const lang of ["en", "ru"] as const) {
  for (const id of ["major-minor", "phrase-ends", "form", "dominant"]) {
    test(`no chord label breaks inside a word: ${id} (${lang})`, async ({ page }) => {
      await page.addInitScript((l) => localStorage.setItem("lang", l), lang);
      await page.goto(`/#/lesson/${id}`);
      // Until the player is ready the score stands at bar 1, not at the looped bars.
      await expect(page.getByRole("button", { name: lang === "ru" ? "Играть" : "Play", exact: true })).toBeEnabled({ timeout: 15_000 });
      await page.locator("#answers button").first().click();
      await page.locator("[data-label]").first().waitFor({ timeout: 5000 });
      await page.evaluate(() => document.fonts.ready);
      const broken = await page.locator("[data-label]").evaluateAll((labels) =>
        labels.flatMap((label) => {
          const text = [...label.childNodes].find((n) => n.nodeType === Node.TEXT_NODE)!;
          return [...text.textContent!.matchAll(/\S+/g)].flatMap((word) => {
            const range = document.createRange();
            range.setStart(text, word.index);
            range.setEnd(text, word.index + word[0].length);
            const tops = new Set([...range.getClientRects()].map((r) => Math.round(r.top)));
            return tops.size > 1 ? [word[0]] : [];
          });
        }),
      );
      expect(broken).toEqual([]);
    });
  }
}
