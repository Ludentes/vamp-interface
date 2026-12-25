// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { FakeContext } from "../test/fakeAudio";
import { HeadMap, tokenName } from "./HeadMap";
import { asSong, parseWordsData, parseWordsPage, percent, type Heads } from "./hood";

const read = (file: string) => JSON.parse(readFileSync(`public/hood/${file}`, "utf8"));
const page = parseWordsPage(read("words.json"));
const data = parseWordsData(read("words.data.json"));

// Two layers of three heads, small enough to work out by hand.
const heads: Heads = {
  layers: 2,
  per_layer: 3,
  total: 6,
  share: [
    [0, 40, 1],
    [80, 0, 0.5],
  ],
  looks: Array.from({ length: 6 }, (_, i) => ({ top: [[1, 10 + i], [2, 5]] as [number, number][], now: 10 + i, other: 1 })),
  tokens: { 1: { text: "фл", kind: "piece", word: "флэшки" }, 2: { text: "\u0301", kind: "stress", word: "флэшки", again: true } },
  off: { B: [[1, 0]], C: [[0, 2]] },
};
const square = (name: RegExp) => screen.getByRole("button", { name });

afterEach(cleanup);

describe("HeadMap", () => {
  it("opens on the strongest head and says what it looks at", () => {
    render(<HeadMap heads={heads} off={[]} lang="en" />);
    expect(square(/^Layer 1, head 0: 80\u00a0% on the sung word$/).getAttribute("aria-pressed")).toBe("true");
    const look = within(screen.getByRole("region", { name: "Layer 1, head 0" }));
    look.getByText("“фл” in “флэшки”");
    look.getByText("the stress mark in “флэшки” (where the word comes back)");
    // Head 3 of 6: 13 + 5 on the two places, the rest elsewhere.
    look.getByText("82 %");
  });

  it("says which heads are off, in the name and with a cross", () => {
    render(<HeadMap heads={heads} off={heads.off.B} lang="en" />);
    const off = square(/^Layer 1, head 0: .*switched off$/);
    expect(off.textContent).toBe("×");
    expect(screen.getAllByRole("button").filter((b) => b.textContent === "×")).toHaveLength(1);
  });

  it("is one stop for the keyboard, and the arrows walk in it without leaving the edge", () => {
    render(<HeadMap heads={heads} off={[]} lang="en" />);
    expect(screen.getAllByRole("button").filter((b) => b.tabIndex === 0)).toHaveLength(1);
    fireEvent.keyDown(square(/^Layer 1, head 0/), { key: "ArrowUp" });
    fireEvent.keyDown(square(/^Layer 0, head 0/), { key: "ArrowUp" });
    fireEvent.keyDown(square(/^Layer 0, head 0/), { key: "ArrowRight" });
    expect(document.activeElement).toBe(square(/^Layer 0, head 1/));
    screen.getByRole("region", { name: "Layer 0, head 1" });
  });

  it("can be chosen by layer and head as well", () => {
    render(<HeadMap heads={heads} off={[]} lang="en" />);
    fireEvent.change(screen.getByLabelText("Head"), { target: { value: "2" } });
    expect(square(/^Layer 1, head 2/).getAttribute("aria-pressed")).toBe("true");
    fireEvent.change(screen.getByLabelText("Layer"), { target: { value: "0" } });
    screen.getByRole("region", { name: "Layer 0, head 2" });
  });
});

describe("the data and the texts of the page", () => {
  it("name every place a head can look at, in both languages", () => {
    for (const token of Object.values(data.heads.tokens)) {
      if (token.kind === "piece" || token.kind === "stress") expect(token.word).toBeTruthy();
      for (const lang of ["en", "ru"] as const) expect(tokenName(token, lang)).not.toMatch(/undefined|^$/);
    }
  });

  it("have a label for each version, and the player's seconds are its quarters", () => {
    expect(page.labels).toHaveLength(data.versions.length);
    const song = asSong(data.versions);
    expect(song.length_q).toBe(16.2);
    expect(song.bpm).toBe(60);
  });

  it("write a share as each language does", () => {
    expect([percent(75.7, "en"), percent(0.8, "ru"), percent(0, "en")]).toEqual(["76\u00a0%", "0,8\u00a0%", "0\u00a0%"]);
  });
});

describe("the pages", () => {
  let files: Record<string, unknown>;
  let sound: boolean;
  const settle = () => act(() => new Promise<void>((r) => setTimeout(r, 0)));
  const open = async (hash: string) => {
    location.hash = hash;
    render(<App />);
    for (let i = 0; i < 4; i++) await settle();
  };

  beforeEach(() => {
    localStorage.setItem("lang", "en");
    const context = new FakeContext();
    for (const version of data.versions) context.durations[version.file] = version.length_s;
    files = Object.fromEntries(["words.json", "words.data.json", "start.json", "start.data.json"].map((f) => [`hood/${f}`, read(f)]));
    sound = true;
    vi.stubGlobal("fetch", async (url: string) => {
      if (url.endsWith(".json")) return { ok: url in files, status: url in files ? 200 : 404, json: async () => files[url] };
      return sound ? context.fetch(url) : { ok: false, status: 404 };
    });
    vi.stubGlobal("AudioContext", function () {
      return Object.assign(context, { close: async () => {} });
    });
    vi.stubGlobal("ResizeObserver", class {
      observe() {}
      unobserve() {}
      disconnect() {}
    });
    vi.stubGlobal("scrollTo", () => {});
    vi.spyOn(console, "error").mockImplementation(() => {});
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    location.hash = "";
  });

  it("the start page shows the way and leads to page 1", async () => {
    await open("#/hood");
    expect(screen.getAllByRole("listitem").length).toBeGreaterThanOrEqual(6);
    expect(screen.getByRole("link", { name: "Where do the words live?" }).getAttribute("href")).toBe("#/hood/words");
  });

  it("page 1 gives nothing away before the answer", async () => {
    await open("#/hood/words");
    expect(document.body.textContent).not.toMatch(/reading head|switched off|The numbers/);
    fireEvent.click(screen.getByRole("button", { name: "The words" }));
    screen.getByText("Yes. In B the words are gone.");
    screen.getByRole("heading", { name: "The numbers" });
  });

  it("the crosses follow the version that is chosen", async () => {
    await open("#/hood/words");
    fireEvent.click(screen.getByRole("button", { name: "Skip to the explanation" }));
    const crossed = () => [...document.querySelectorAll(".head-map [data-off]")].length;
    expect(crossed()).toBe(0);
    fireEvent.click(screen.getByRole("button", { name: /^Version B/ }));
    expect(crossed()).toBe(7);
    square(/^Layer 3, head 10: .*switched off$/);
    fireEvent.click(screen.getByRole("button", { name: /^Version C/ }));
    expect(crossed()).toBe(7);
    square(/^Layer 5, head 1: .*switched off$/);
  });

  it("without the sound it says so and still shows the numbers and the map", async () => {
    sound = false;
    await open("#/hood/words");
    expect(screen.getByRole("alert").textContent).toMatch(/recordings could not be loaded/);
    fireEvent.click(screen.getByRole("button", { name: "Skip to the explanation" }));
    expect(screen.getAllByRole("table")).toHaveLength(2);
    expect(document.querySelectorAll(".head-map button")).toHaveLength(384);
    // B and C cannot be played, but their heads can still be shown.
    const crosses = within(screen.getByRole("group", { name: "Crosses for version" }));
    fireEvent.click(crosses.getByRole("button", { name: "C" }));
    square(/^Layer 5, head 1: .*switched off$/);
    fireEvent.click(crosses.getByRole("button", { name: "A" }));
    expect(document.querySelectorAll(".head-map [data-off]")).toHaveLength(0);
  });

  it("without the data it says that the page could not be loaded", async () => {
    delete files["hood/words.data.json"];
    await open("#/hood/words");
    expect(screen.getByRole("alert").textContent).toMatch(/could not be loaded/);
  });
});
