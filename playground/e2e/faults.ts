import type { Page } from "@playwright/test";

/** What is wrong with the layout just now: sideways scroll, cut or broken chord words, syllables that touch. */
export const faults = (page: Page) =>
  page.evaluate(() => {
    const found: string[] = [];
    const root = document.documentElement;
    if (root.scrollWidth > root.clientWidth) found.push(`sideways scroll ${root.scrollWidth - root.clientWidth}px`);
    for (const label of document.querySelectorAll<HTMLElement>("[data-label]")) {
      const words = label.textContent!;
      if (label.scrollWidth > label.clientWidth + 1 || label.scrollHeight > label.clientHeight + 1) {
        found.push(`cut chord label "${words}" in ${label.clientWidth}px`);
      }
    }
    for (const label of document.querySelectorAll(".chord [data-label], .version-key > span:last-child")) {
      const walker = document.createTreeWalker(label, NodeFilter.SHOW_TEXT);
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        for (const match of node.textContent!.matchAll(/\S+/g)) {
          const range = document.createRange();
          range.setStart(node, match.index);
          range.setEnd(node, match.index + match[0].length);
          const lines = new Set([...range.getClientRects()].map((r) => Math.round(r.top)));
          if (lines.size > 1) found.push(`word broken: "${match[0]}"`);
        }
      }
    }
    for (const line of document.querySelectorAll("[data-syllables]")) {
      const boxes = [...line.children].map((e) => {
        const range = document.createRange();
        range.selectNodeContents(e.firstChild!);
        return { text: e.firstChild!.textContent, box: range.getBoundingClientRect() };
      });
      boxes.forEach((a, i) =>
        boxes.slice(i + 1).forEach((b) => {
          const sameLine = Math.abs(a.box.top - b.box.top) < 8;
          const gap = Math.max(b.box.left - a.box.right, a.box.left - b.box.right);
          if (sameLine && gap < 3) found.push(`syllables touch: ${a.text} / ${b.text} (${gap.toFixed(1)}px)`);
        }),
      );
    }
    return found;
  });
