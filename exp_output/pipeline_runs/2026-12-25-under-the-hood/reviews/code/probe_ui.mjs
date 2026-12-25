// Browser probes against a dev server on 5233 (run from playground/: node <this file>).
import { createRequire } from "node:module";
const { chromium } = createRequire("/home/newub/w/vamp-interface/playground/package.json")("@playwright/test");
const D = "/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-under-the-hood/reviews/code/";
const U = "http://127.0.0.1:5233/";
const b = await chromium.launch({ channel: "chrome", args: ["--autoplay-policy=no-user-gesture-required"] });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const open = async (hash, vp = { width: 360, height: 740 }, init) => {
  const c = await b.newContext({ viewport: vp });
  const p = await c.newPage();
  await p.addInitScript(() => localStorage.setItem("lang", "en"));
  if (init) await p.addInitScript(init);
  p.on("pageerror", (e) => console.log("pageerror", e.message));
  await p.goto(U + hash);
  await sleep(1200);
  return p;
};
const audios = (p) => p.evaluate(() => (window.__a ?? [...document.querySelectorAll("audio")]).map((a) => ({ paused: a.paused, t: +a.currentTime.toFixed(2), in: a.isConnected })));

// 1. The e2e word-clip assertions with the seek to the word removed.
{
  const p = await open("#/hood", undefined, () => Object.defineProperty(HTMLMediaElement.prototype, "currentTime", { set() {}, get: Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, "currentTime").get }));
  const t0 = Date.now();
  await p.getByRole("button", { name: "Play just the word" }).click();
  const clip = p.locator("audio").last();
  let ok = false;
  while (Date.now() - t0 < 5000 && !ok) { ok = await clip.evaluate((a) => !a.paused && a.currentTime > 4); await sleep(20); }
  let stopped = false; const t1 = Date.now();
  while (Date.now() - t1 < 5000 && !stopped) { stopped = await clip.evaluate((a) => a.paused); await sleep(50); }
  console.log("1 no-seek clip: passes poll1", ok, "poll2", stopped, "end", await clip.evaluate((a) => a.currentTime), "took s", (Date.now() - t0) / 1000);
  await p.context().close();
}
// 2. Leaving the page while the whole song plays; switching language mid-play.
{
  const p = await open("#/hood");
  await p.getByRole("button", { name: /^(Listen|Play)/ }).first().click();
  await sleep(600);
  await p.getByRole("button", { name: "Русский" }).click();
  await sleep(500);
  console.log("2a after language switch", await audios(p));
  await p.evaluate(() => { window.__a = [...document.querySelectorAll("audio")]; location.hash = "#/hood/words"; });
  await sleep(700);
  console.log("2b after leaving", await audios(p));
  await p.context().close();
}
// 3. Page 1: map focus, contrast, target size, live region, overflow at 320, no sound.
{
  const p = await open("#/hood/words", { width: 320, height: 640 });
  await p.getByRole("button", { name: "Skip to the explanation" }).click();
  await sleep(300);
  const style = () => p.locator('.head-map button[aria-pressed="true"]').evaluate((e) => { const s = getComputedStyle(e); return `${s.outlineStyle} ${s.outlineWidth} ${s.outlineColor} ${s.boxShadow}`; });
  console.log("3a chosen, not focused:", await style());
  await p.getByText("White: nothing").scrollIntoViewIfNeeded();
  await p.locator(".head-map").screenshot({ path: D + "map-unfocused.png" });
  await p.locator(".head-map").evaluate((g) => g.previousElementSibling);
  await p.evaluate(() => { const g = document.querySelector(".head-map"); const prev = document.createElement("button"); prev.id = "pre"; g.before(prev); prev.focus(); });
  await p.keyboard.press("Tab");
  console.log("3b chosen, keyboard focus:", await style(), "focus-visible", await p.evaluate(() => document.activeElement.matches(".head-map button:focus-visible")));
  await p.locator(".head-map").screenshot({ path: D + "map-focused.png" });
  console.log("3c target", await p.locator(".head-map button").first().boundingBox(), "overflow320", await p.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth));
  console.log("3d live region text on one arrow press:", (await p.locator('.head-map').locator("xpath=../following-sibling::*[@role='status']").innerText()).replace(/\n+/g, " | "));
  await p.screenshot({ path: D + "words-320.png", fullPage: true });
  await p.context().close();
}
// 4. One recording missing: can the crosses of B be seen?
{
  const c = await b.newContext(); const p = await c.newPage();
  await p.addInitScript(() => localStorage.setItem("lang", "en"));
  await p.route("**/hood/words_*.m4a", (r) => r.fulfill({ status: 404 }));
  await p.goto(U + "#/hood/words"); await sleep(1200);
  await p.getByRole("button", { name: "Skip to the explanation" }).click();
  console.log("4 no sound: B disabled", await p.getByRole("button", { name: /^Version B/ }).isDisabled(), "crosses", await p.locator(".head-map [data-off]").count());
  await c.close();
}
// 5. Front page and start page at 320.
for (const h of ["", "#/hood"]) {
  const p = await open(h, { width: 320, height: 640 });
  console.log("5 overflow", h || "front", await p.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth));
  await p.screenshot({ path: D + `p5-${h ? "start" : "front"}-320.png`, fullPage: true });
  await p.context().close();
}
await b.close();
