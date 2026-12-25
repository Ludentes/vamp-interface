// On a phone: after tapping a square of the top layers, is anything of the head's panel on screen?
import { createRequire } from "node:module";
const { chromium } = createRequire("/home/newub/w/vamp-interface/playground/package.json")("@playwright/test");
const D = "/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-under-the-hood/reviews/code/";
const b = await chromium.launch({ channel: "chrome" });
for (const [w, h] of [[360, 740], [390, 664]]) {
  const p = await (await b.newContext({ viewport: { width: w, height: h }, hasTouch: true })).newPage();
  await p.addInitScript(() => localStorage.setItem("lang", "en"));
  await p.goto("http://127.0.0.1:5233/#/hood/words");
  await p.getByRole("button", { name: "Skip to the explanation" }).click();
  await p.waitForTimeout(800);
  await p.evaluate(() => { const g = document.querySelector(".head-map"); const d = document.querySelector(".deck"); window.scrollTo(0, g.getBoundingClientRect().top + scrollY - d.getBoundingClientRect().height - 8); });
  await p.getByRole("button", { name: /^Layer 3, head 10:/ }).tap();
  await p.waitForTimeout(300);
  console.log(w, h, await p.evaluate(() => { const s = document.querySelector(".head-map").parentElement.nextElementSibling; return { panelTop: Math.round(s.getBoundingClientRect().top), viewport: innerHeight, deckBottom: Math.round(document.querySelector(".deck").getBoundingClientRect().bottom) }; }));
  await p.screenshot({ path: D + `phone-tap-${w}.png` });
}
await b.close();
