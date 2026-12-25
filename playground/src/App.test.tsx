// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { FakeContext } from "./test/fakeAudio";
import { fixtureSong } from "./test/fixture";
import lessonFixture from "./test/fixtures/lesson-dominant.json";

const lesson = { ...lessonFixture, song: "test", focus_bars: [2, 3] };

let ctx: FakeContext;
let release: () => void;

/** JSON answers at once; stems wait for `release`, so the loading state can be seen. */
function serve(files: Record<string, unknown>) {
  const gate = new Promise<void>((resolve) => (release = resolve));
  vi.stubGlobal("fetch", async (url: string) => {
    if (url.endsWith(".json")) {
      const data = files[url];
      return { ok: data !== undefined, status: data ? 200 : 404, json: async () => data };
    }
    await gate;
    return ctx.fetch(url);
  });
}

const FILES = {
  "songs/test/song.json": fixtureSong(),
  "lessons/index.json": ["dominant"],
  "lessons/dominant.json": lesson,
};

const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>("button", { name });
const settle = () => act(() => new Promise<void>((r) => setTimeout(r, 0)));
const key = (k: string, target: Element = document.body) => fireEvent.keyDown(target, { key: k });

async function open(hash: string, { loaded = true } = {}) {
  location.hash = hash;
  render(<App />);
  await settle();
  if (loaded) {
    release();
    await settle();
  }
}

beforeEach(() => {
  ctx = new FakeContext();
  serve(FILES);
  vi.stubGlobal("AudioContext", function () {
    return Object.assign(ctx, { close: async () => {} });
  });
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  vi.stubGlobal("scrollTo", () => {});
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
  location.hash = "";
});

describe("moving between pages", () => {
  it("puts the focus on the new page's heading", async () => {
    await open("", { loaded: false });
    location.hash = "#/lesson/dominant";
    await settle();
    await settle();
    expect(document.activeElement).toBe(screen.getByRole("heading", { level: 1 }));
  });
});

describe("home", () => {
  it("offers the lessons by their questions, and the song", async () => {
    await open("", { loaded: false });
    expect(screen.getByRole("link", { name: /What does a dominant chord do/ }).getAttribute("href")).toBe(
      "#/lesson/dominant",
    );
    expect(screen.getByRole("link", { name: /step by step/i }).getAttribute("href")).toBe("#/song/test");
  });

  it("says under each lesson how many versions and how long", async () => {
    await open("", { loaded: false });
    await settle();
    expect(screen.getByText("2 versions to compare. The song lasts 0:08.")).toBeTruthy();
  });

  it("gives the length of the recording, which is what the player shows", async () => {
    const song = fixtureSong();
    song.variants[0].stems.band = { file: "band.m4a", length_s: 69.058 };
    serve({ ...FILES, "songs/test/song.json": song });
    await open("", { loaded: false });
    await settle();
    expect(screen.getByText(/The song lasts 1:09\./)).toBeTruthy();
  });

  it("says when a lesson could not be loaded", async () => {
    serve({ ...FILES, "lessons/index.json": ["dominant", "lost"] });
    await open("", { loaded: false });
    expect(screen.getByRole("link", { name: /dominant chord/ })).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("lost");
  });

  it("leads to the real song when there are no lessons", async () => {
    serve({});
    await open("", { loaded: false });
    expect(screen.getByRole("link", { name: /step by step/i }).getAttribute("href")).toBe("#/song/umka-jazz");
  });

  it("is in Russian on request, and remembers it", async () => {
    await open("", { loaded: false });
    fireEvent.click(button("Русский"));
    expect(screen.getByRole("link", { name: /Что делает доминантовый/ })).toBeTruthy();
    expect(document.documentElement.lang).toBe("ru");
    expect(localStorage.getItem("lang")).toBe("ru");
  });
});

describe("a lesson", () => {
  const explanation = /Only one thing differs/;

  it("says it is loading and keeps play and versions disabled until then", async () => {
    await open("#/lesson/dominant", { loaded: false });
    expect(screen.getByRole("status").textContent).toContain("Loading");
    expect(button("Play").disabled).toBe(true);
    expect(button(/^Version B/).disabled).toBe(true);
    release();
    await settle();
    expect(button("Play").disabled).toBe(false);
    expect(button(/^Version B/).disabled).toBe(false);
  });

  it("asks first: versions are only A and B, and nothing is explained", async () => {
    await open("#/lesson/dominant");
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("What does a dominant chord do?");
    expect(screen.getByText("Which one sounds finished?")).toBeTruthy();
    expect(screen.queryByText(explanation)).toBeNull();
    expect(document.body.textContent).not.toMatch(/V7|pull|Dominant \(/);
    expect(screen.queryByRole("link", { name: /step by step/i })).toBeNull();
  });

  it.each([["B sounds finished"], ["I hear no difference"], ["Skip to the explanation"]])("explains after %s", async (answer) => {
    await open("#/lesson/dominant");
    const choices = screen.getByRole("group", { name: "Which one sounds finished?" });
    fireEvent.click(screen.getByText(answer, { selector: `#${choices.id} button` }));
    expect(screen.getByText(explanation)).toBeTruthy();
    expect(button("Version A: Pulls home (dominant)")).toBeTruthy();
    expect(screen.getByRole("link", { name: /step by step/i }).getAttribute("href")).toBe("#/song/test");
  });

  it("loops the focus bars until the whole song is asked for", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(button("Play"));
    expect(ctx.live[0]).toMatchObject({ loop: true, loopStart: 2, loopEnd: 6 });
    fireEvent.click(button("Play the whole song"));
    expect(ctx.live[0].loop).toBe(false);
    fireEvent.click(button("Back to bars 2–3"));
    expect(ctx.live[0]).toMatchObject({ loop: true, loopStart: 2, loopEnd: 6 });
  });

  it.each([["paused", false], ["playing", true]])(
    "Play the whole song, pressed while %s, plays from the start",
    async (_name, playing) => {
      await open("#/lesson/dominant");
      if (playing) {
        fireEvent.click(button("Play"));
        ctx.currentTime += 1;
      }
      fireEvent.click(button("Play the whole song"));
      expect(button("Pause")).toBeTruthy();
      expect(ctx.live[0]).toMatchObject({ loop: false, started: { offset: 0 } });
    },
  );

  it("lists only what this version newly rubs, and nothing where the chords are left out", async () => {
    const song = fixtureSong();
    song.variants[1].checks.push({ en: "An old rub.", ru: "Старое трение.", new: false });
    song.variants[0].checks = [{ en: "An old rub.", ru: "Старое трение.", new: false }];
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.queryByText(/Where the singing rubs/)).toBeNull();
    key("2");
    expect(screen.getByText(/Bar 2: a clash/)).toBeTruthy();
    expect(screen.queryByText("An old rub.")).toBeNull();
    cleanup();
    serve({ ...FILES, "songs/test/song.json": song, "lessons/dominant.json": { ...lesson, hide_chords: true } });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    key("2");
    expect(screen.queryByText(/Where the singing rubs|a clash/)).toBeNull();
  });

  it.each([
    ["colour", "colour", "colour", /Colour: a chord there for its sound/],
    ["stop", "colour", "stop", /Stop: a resting place/],
    ["pull", "D", "pull", /Pull: the dominant too/],
    ["pull elsewhere", "D", "pull elsewhere", /Pull elsewhere \(a secondary dominant\): a pull towards another chord/],
  ])("explains “%s” only while such a block is on screen", async (_name, fn, plain, line) => {
    const song = fixtureSong();
    song.length_q = 32;
    song.bars = 8;
    // Bar 5, on the second page of the score.
    for (const variant of song.variants) {
      for (const c of variant.chords) if (c.plain.en === "pull") c.plain = { en: "pull home", ru: "тянет домой" };
      variant.chords.push({ onset_q: 16, symbol: "C", roman: "VI", function: fn as "D", plain: { en: plain, ru: plain } });
      variant.chords.push({ ...variant.chords[2], onset_q: 20 });
    }
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/song/test");
    expect(screen.queryByText(line)).toBeNull();
    for (let bar = 0; bar < 4; bar++) key("ArrowRight");
    expect(screen.getByText("Bar 5 of 8")).toBeTruthy();
    expect(screen.getByText(line)).toBeTruthy();
  });

  it("is played from the keyboard: space, digits and arrows", async () => {
    await open("#/lesson/dominant");
    key(" ");
    expect(ctx.live.length).toBeGreaterThan(0);
    key("2");
    expect(button(/^Version B/).getAttribute("aria-pressed")).toBe("true");
    key("ArrowRight", button(/^Version B/));
    expect(screen.getByText("Bar 3 of 4")).toBeTruthy();
    key("ArrowLeft");
    expect(screen.getByText("Bar 2 of 4")).toBeTruthy();
    key(" ", button(/^Version B/)); // space on a version button still plays and pauses
    expect(ctx.live).toHaveLength(0);
    key("1");
    expect(button(/^Version A/).getAttribute("aria-pressed")).toBe("true");
  });

  it("shows the current chord in words, and chord names only on request", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    const now = () => screen.getByTestId("now").textContent;
    expect(now()).toBe("Now: pull");
    expect(document.querySelector("[data-level]")!.textContent).not.toMatch(/ii7/);
    const changed = document.querySelectorAll("[data-changed]");
    expect(changed).toHaveLength(1);
    expect(changed[0].textContent).toContain("pull");
    expect(changed[0].textContent).toContain("◆");
    key("2");
    expect(now()).toBe("Now: away");
    expect(screen.getByText(/Bar 2: a clash/)).toBeTruthy();
    fireEvent.click(button("Show chord names"));
    // The names the texts use (B7, Am7), not Roman numerals.
    expect(now()).toBe("Now: away · Abmaj7");
    const score = screen.getAllByRole("group", { name: /^Bar/ })[0].textContent;
    expect(score).toMatch(/Abmaj7/);
    expect(score).not.toMatch(/IVmaj7|ii7/);
    fireEvent.click(button("Hide chord names"));
    expect(screen.queryByRole("button", { name: "Hide chord names" })).toBeNull();
    expect(now()).toBe("Now: away");
  });

  it("puts Play above the version keys, and says what to listen for before it", async () => {
    await open("#/lesson/dominant");
    const hint = screen.getByText(/the moment just before each line/);
    const follows = (a: Node, b: Node) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
    expect(follows(hint, button("Play"))).toBe(true);
    expect(follows(button("Play"), button(/^Version A/))).toBe(true);
  });

  it("after an answer, replies to it and says which version does what", async () => {
    await open("#/lesson/dominant");
    expect(document.body.textContent).not.toMatch(/dominant \)|Pulls home|leans towards/);
    fireEvent.click(screen.getByText("B sounds finished"));
    expect(screen.getByText(/You answered: B sounds finished/)).toBeTruthy();
    expect(screen.getByText(/does not lean towards it/)).toBeTruthy();
    const list = screen.getByRole("list", { name: "Which version is which" });
    expect(within(list).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
      "A: Pulls home (dominant)",
      "B: Stays away (subdominant)",
    ]);
  });

  const follows = (a: Node, b: Node) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);

  it("shows the reply, then the score, then the explanation", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(screen.getByText("B sounds finished"));
    const reply = screen.getByText(/does not lean towards it/);
    const score = screen.getAllByRole("group", { name: /^Bar/ })[0];
    expect(follows(reply, score)).toBe(true);
    expect(follows(score, screen.getByText(explanation))).toBe(true);
  });

  const five = ["One.", "Two.", "Three.", "Four.", "Five."].map((w) => ({ text: { en: w, ru: w } }));

  it("on a narrow screen keeps paragraphs after the third behind Read more", async () => {
    serve({ ...FILES, "lessons/dominant.json": { ...lesson, explanation: five } });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    // The hiding is by width, in CSS; a wide screen shows everything and has no button.
    const hidden = (text: string) => screen.getByText(text).closest(".max-sm\\:hidden") !== null;
    expect(["One.", "Two.", "Three."].map(hidden)).toEqual([false, false, false]);
    expect(["Four.", "Five."].map(hidden)).toEqual([true, true]);
    const more = button("Read more");
    expect(more.className).toContain("sm:hidden");
    expect(more.getAttribute("aria-expanded")).toBe("false");
    expect(follows(screen.getByText("Three."), more)).toBe(true);
    expect(follows(more, screen.getByText("Four."))).toBe(true);
    fireEvent.click(more);
    expect(hidden("Four.")).toBe(false);
    expect(screen.queryByRole("button", { name: "Read more" })).toBeNull();
    expect(document.activeElement).toBe(screen.getByText("Four."));
  });

  it("offers no Read more for a short explanation", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.queryByRole("button", { name: "Read more" })).toBeNull();
  });

  it("says where the player is in words, on the slider", async () => {
    await open("#/lesson/dominant");
    expect(screen.getByRole("slider", { name: "Position in the song" }).getAttribute("aria-valuetext")).toBe("Bar 2 of 4");
  });

  it("while a key is held: space toggles once and never scrolls, digits once, arrows keep stepping", async () => {
    await open("#/lesson/dominant");
    const held = (k: string) => fireEvent.keyDown(document.body, { key: k, repeat: true });
    key(" ");
    expect(held(" ")).toBe(false); // default prevented: the page does not scroll
    expect(ctx.live.length).toBeGreaterThan(0);
    held("2");
    expect(button(/^Version A/).getAttribute("aria-pressed")).toBe("true");
    held("ArrowRight");
    expect(screen.getByText("Bar 3 of 4")).toBeTruthy();
    held("ArrowLeft");
    expect(screen.getByText("Bar 2 of 4")).toBeTruthy();
  });

  it("plays on space with the whole-song link focused", async () => {
    await open("#/lesson/dominant");
    key(" ", button("Play the whole song"));
    expect(ctx.live.length).toBeGreaterThan(0);
  });

  it("with three versions, says what A is compared with", async () => {
    const song = fixtureSong();
    song.variants.push({ ...song.variants[0], id: "third" });
    serve({ ...FILES, "songs/test/song.json": song, "lessons/dominant.json": { ...lesson, variants: ["original", "dominant-iv", "third"], labels: undefined } });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.getByText("Marked: what differs from B and C.")).toBeTruthy();
    expect(document.querySelectorAll("[data-changed]")).toHaveLength(1);
    key("2");
    expect(screen.getByText("Marked: what differs from A.")).toBeTruthy();
    key("3"); // the same score as A: nothing is marked, so nothing is said to be
    expect(screen.queryByText(/^Marked:/)).toBeNull();
  });

  it("with three versions, one outline for a note both others move, also after switching", async () => {
    const song = fixtureSong();
    const pushed = song.variants[0].melody.map((n, i) => (i === 1 ? { ...n, onset_q: 1.5 } : n));
    song.variants[1].melody = pushed;
    song.variants.push({ ...song.variants[1], id: "third" });
    serve({
      ...FILES,
      "songs/test/song.json": song,
      "lessons/dominant.json": { ...lesson, focus_bars: [1, 2], variants: ["original", "dominant-iv", "third"], labels: undefined },
    });
    const errors = vi.spyOn(console, "error");
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    const ghosts = () => document.querySelectorAll("[data-ghost]").length;
    for (const version of ["1", "2", "1", "3", "1"]) {
      key(version);
      expect(ghosts(), `version ${version}`).toBe(1);
    }
    expect(errors).not.toHaveBeenCalled();
    errors.mockRestore();
  });

  it("is named in the browser tab by the lesson's title", async () => {
    await open("#/lesson/dominant");
    expect(document.title).toBe("Test lesson: the chord before home | Music theory playground");
  });

  const choice = (label: string) =>
    within(screen.getByRole("group", { name: /in the whole song/i })).getByRole("button", { name: label });

  it.each([["the version already playing", "Pulls home (dominant)"], ["the other version", "Stays away (subdominant)"]])(
    "change it yourself, pressing %s: the whole song from the top, playing",
    async (_name, label) => {
      await open("#/lesson/dominant");
      fireEvent.click(button("Skip to the explanation"));
      fireEvent.click(button("Play"));
      ctx.currentTime += 1;
      fireEvent.click(choice(label));
      expect(choice(label).getAttribute("aria-pressed")).toBe("true");
      expect(button("Pause")).toBeTruthy();
      expect(ctx.live[0]).toMatchObject({ loop: false, started: { offset: 0 } });
      expect(button("Back to bars 2–3")).toBeTruthy();
      // Keys still work with the choice focused.
      key("2", choice(label));
      expect(button(/^Version B/).getAttribute("aria-pressed")).toBe("true");
      key(" ", choice(label));
      expect(ctx.live).toHaveLength(0);
    },
  );

  it("starts on its own A, and downloads only its own versions", async () => {
    const song = fixtureSong();
    const extra = { ...song.variants[0], id: "extra", stems: { ...song.variants[0].stems, voice: { file: "extra.m4a", length_s: 8 } } };
    song.variants.push(extra);
    serve({ ...FILES, "songs/test/song.json": song, "lessons/dominant.json": { ...lesson, variants: ["dominant-iv", "original"] } });
    await open("#/lesson/dominant");
    expect(button(/^Version A/).getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(button("Play"));
    expect(ctx.level("voice-dominant-iv.m4a")).toBe(1);
    expect(ctx.live.map((s) => s.buffer!.url).join()).not.toContain("extra");
  });

  it("shows a moved note on the beat grid, in words as well as shape", async () => {
    const song = fixtureSong();
    song.variants[1].chords = song.variants[0].chords;
    song.variants[1].melody = song.variants[0].melody.map((n, i) => (i === 1 ? { ...n, onset_q: 1.5 } : n));
    serve({ ...FILES, "songs/test/song.json": song, "lessons/dominant.json": { ...lesson, focus_bars: [1, 2] } });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(document.querySelectorAll("[data-beat]").length).toBeGreaterThanOrEqual(8);
    expect(document.querySelectorAll('[data-beat="bar"]').length).toBeGreaterThanOrEqual(2);
    expect(document.querySelectorAll("[data-note][data-changed]")).toHaveLength(1);
    expect(document.querySelectorAll("[data-ghost]")).toHaveLength(1);
    expect(screen.getByText("вхо").textContent).toBe("вхо (differs)");
    expect(screen.getByText(/starts at another time/)).toBeTruthy();
    expect(screen.queryByText(/◆ marks a chord/)).toBeNull(); // no chord differs here
    expect(screen.getByText(/thin lines are the beats/i)).toBeTruthy();
  });

  it("explains the chords by how much they want to move on", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.getByText(/the more it wants to move on/i)).toBeTruthy();
    expect(screen.getByText(/◆ marks a chord/)).toBeTruthy();
    expect(screen.queryByText(/further from home/)).toBeNull();
  });

  it("ends with Try your ear, when the lesson has it", async () => {
    serve({ ...FILES, "lessons/dominant.json": { ...lesson, check: { en: "Now find the ending by ear.", ru: "Найдите конец на слух." } } });
    await open("#/lesson/dominant");
    expect(screen.queryByRole("heading", { name: "Try your ear" })).toBeNull();
    fireEvent.click(button("Skip to the explanation"));
    const heading = screen.getByRole("heading", { name: "Try your ear" });
    const before = screen.getByRole("heading", { name: "Change it yourself" });
    expect(before.compareDocumentPosition(heading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByText("Now find the ending by ear.")).toBeTruthy();
    key("2");
    fireEvent.click(button("Play the whole song from the start"));
    expect(button("Pause")).toBeTruthy();
    // The question speaks of the first version, whichever was on.
    expect(button(/^Version A/).getAttribute("aria-pressed")).toBe("true");
    expect(ctx.live[0]).toMatchObject({ loop: false, started: { offset: 0 } });
    expect(button("Back to bars 2–3")).toBeTruthy();
  });

  it("answers Try your ear only on request", async () => {
    const check = { en: "Which one ends at home?", ru: "Какой кончается дома?" };
    const check_answer = { en: "The first one does.", ru: "Первый." };
    serve({ ...FILES, "lessons/dominant.json": { ...lesson, check, check_answer } });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.queryByText("The first one does.")).toBeNull();
    const reveal = button("Show the answer");
    expect(reveal.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(reveal);
    expect(reveal.getAttribute("aria-expanded")).toBe("true");
    // Announced to a screen reader, and below the button, so that nothing above it moves.
    expect(screen.getByRole("status").textContent).toBe("The first one does.");
    expect(follows(reveal, screen.getByText("The first one does."))).toBe(true);
    fireEvent.click(button("Hide the answer"));
    expect(screen.queryByText("The first one does.")).toBeNull();
    expect(button("Show the answer")).toBeTruthy();
  });

  it("offers no answer when the lesson has none", async () => {
    serve({ ...FILES, "lessons/dominant.json": { ...lesson, check: { en: "Listen.", ru: "Слушайте." } } });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.queryByRole("button", { name: "Show the answer" })).toBeNull();
  });

  it("has no such step without it", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.queryByRole("heading", { name: "Try your ear" })).toBeNull();
  });

  it("leaves the chords out of the score when the lesson says so", async () => {
    serve({ ...FILES, "lessons/dominant.json": { ...lesson, focus_bars: [1, 2], hide_chords: true } });
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(document.querySelectorAll("[data-level]")).toHaveLength(0);
    expect(screen.queryByTestId("now")).toBeNull();
    expect(screen.queryByRole("button", { name: "Show chord names" })).toBeNull();
    expect(screen.queryByText(/Blocks are chords|◆ marks a chord/)).toBeNull();
    expect(document.querySelectorAll("[data-note]").length).toBeGreaterThan(0);
    expect(document.querySelectorAll("[data-beat]").length).toBeGreaterThan(0);
    expect(screen.getByText("вхо")).toBeTruthy();
    expect(screen.getByText(/thin lines are the beats/i)).toBeTruthy();
  });

  it("disables a version whose audio failed and says so", async () => {
    ctx.broken.add("voice-dominant-iv.m4a");
    await open("#/lesson/dominant");
    expect(button(/^Version B/).disabled).toBe(true);
    expect(screen.getByRole("alert").textContent).toContain("B");
    expect(button(/^Version A/).disabled).toBe(false);
  });

  it("plays finished recordings: no volume of band and voice, no link to steps the song does not have", async () => {
    const song = fixtureSong();
    song.steps = [];
    for (const v of song.variants) v.stems = { band: { file: `${v.id}.m4a`, length_s: 8 } };
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/lesson/dominant");
    expect(screen.queryByText("Volume")).toBeNull();
    fireEvent.click(button(lesson.choices[0].en));
    expect(screen.queryByRole("link", { name: /step by step/ })).toBeNull();
    expect(screen.getByText(lesson.explanation[0].text.en)).toBeTruthy();
  });

  it("says when there is no such lesson", async () => {
    await open("#/lesson/nope", { loaded: false });
    expect(screen.getByRole("alert").textContent).toContain("nope");
  });
});

describe("one lesson, two songs", () => {
  /** The same song sung in English: its own id, title and files. */
  const english = () => {
    const song = fixtureSong();
    song.id = "test-en";
    song.language = "en";
    song.title = { en: "The museum wakes, sung", ru: "Английская" };
    for (const variant of song.variants) {
      variant.stems = {
        band: { file: "en-band.m4a", length_s: 8 },
        voice: { file: "en-voice.m4a", length_s: 8 },
      };
    }
    return song;
  };
  const paired = { ...lesson, song: { en: "test-en", ru: "test" } };
  const both = () =>
    serve({
      ...FILES,
      "songs/test/song.json": { ...fixtureSong(), title: { en: "Sung in the original", ru: "Русская" } },
      "songs/test-en/song.json": english(),
      "lessons/dominant.json": paired,
    });
  const loaded = async () => {
    await settle();
    release();
    await settle();
    await settle();
  };
  const playing = () => ctx.live.map((s) => s.buffer!.url).join();
  const note = () => screen.queryAllByText(/The song is sung in Russian/);

  it("plays the song of the page's language", async () => {
    both();
    await open("#/lesson/dominant");
    await settle();
    fireEvent.click(button("Play"));
    expect(playing()).toContain("songs/test-en/");
    expect(note()).toHaveLength(0);
  });

  it("switching language stops playback and starts the lesson over on the other song, at the same bars", async () => {
    both();
    await open("#/lesson/dominant");
    await settle();
    fireEvent.click(button("Skip to the explanation"));
    fireEvent.click(button("Play the whole song"));
    expect(ctx.live.length).toBeGreaterThan(0);
    fireEvent.click(button("Русский"));
    expect(ctx.live).toHaveLength(0);
    await loaded();
    expect(location.hash).toBe("#/lesson/dominant");
    expect(screen.queryByRole("heading", { name: "Что изменилось" })).toBeNull();
    fireEvent.click(button("Играть"));
    expect(playing()).toContain("songs/test/");
    expect(playing()).not.toContain("test-en");
    expect(ctx.live[0]).toMatchObject({ loop: true, loopStart: 2, loopEnd: 6 });
  });

  it("plays the Russian song when the English one is missing, and says so once", async () => {
    serve({ ...FILES, "lessons/dominant.json": paired });
    vi.spyOn(console, "warn").mockImplementation(() => {});
    await open("#/lesson/dominant");
    await loaded();
    expect(note()).toHaveLength(1);
    fireEvent.click(button("Play"));
    expect(playing()).toContain("songs/test/");
    vi.restoreAllMocks();
  });

  it.each(["", "#/lesson/dominant", "#/song/test"])("says once that a Russian song is sung in Russian (%s)", async (page) => {
    await open(page);
    await settle();
    expect(note()).toHaveLength(1);
    fireEvent.click(button("Русский"));
    await settle();
    expect(note()).toHaveLength(0);
    expect(document.body.textContent).not.toContain("поётся по-русски");
  });

  it("on the front page, links to the song of the page's language", async () => {
    both();
    await open("", { loaded: false });
    await settle();
    const link = () => screen.getByRole("link", { name: /step by step|шаг за шагом/i }).getAttribute("href");
    expect(link()).toBe("#/song/test-en");
    expect(note()).toHaveLength(0);
    fireEvent.click(button("Русский"));
    await settle();
    expect(link()).toBe("#/song/test");
  });

  it.each(["#/song/test", "#/song/test-en"])("shows the song of the page's language at %s", async (page) => {
    both();
    await open(page);
    await loaded();
    const h1 = () => screen.getByRole("heading", { level: 1 }).textContent;
    expect(h1()).toBe("The museum wakes, sung");
    fireEvent.click(button("Play"));
    fireEvent.click(button("Русский"));
    expect(ctx.live).toHaveLength(0);
    await loaded();
    expect(h1()).toBe("Русская");
    expect(location.hash).toBe(page);
  });
});

describe("the browser tab", () => {
  it.each([
    ["", "Music theory playground", "Теория музыки на слух"],
    ["#/lesson/dominant", "Test lesson: the chord before home | Music theory playground", `${lesson.title.ru} | Теория музыки на слух`],
    ["#/song/test", "The song, step by step | Music theory playground", "Песня шаг за шагом | Теория музыки на слух"],
    ["#/lesson/nope", "Music theory playground", "Теория музыки на слух"],
  ])("is named in the page's language (%s)", async (page, en, ru) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    await open(page);
    await settle();
    expect(document.title).toBe(en);
    fireEvent.click(button("Русский"));
    await settle();
    expect(document.title).toBe(ru);
    vi.restoreAllMocks();
  });
});

describe("the song view", () => {
  const steps = () => [...document.querySelectorAll<HTMLElement>(".step")];

  it("shows each step as its title, one line and its audio; the rest opens on request", async () => {
    const song = fixtureSong();
    Object.assign(song.steps[0], {
      summary: { en: "Four-note chords.", ru: "Аккорды из четырёх нот." },
      why: { en: "They colour the way home.", ru: "Они красят дорогу домой." },
    });
    song.steps.push({ ...song.steps[0], id: "idea", title: { en: "Idea", ru: "Идея" }, files: [] });
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/song/test");
    const [first] = steps();
    const more = first.querySelector("details")!;
    expect(more.open).toBe(false);
    expect(more.querySelector("summary")!.textContent).toBe("Reasons and other options: Chords");
    for (const text of ["Sevenths that lead home.", "They colour the way home.", "Triads", "Plainer."]) {
      expect(more.textContent).toContain(text);
    }
    const line = within(first).getByText("Four-note chords.");
    expect(line.closest("details")).toBeNull();
    // Nothing that opens sits above what the reader was looking at.
    const listen = button("Listen: Chords");
    expect(line.compareDocumentPosition(listen) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(listen.compareDocumentPosition(more) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const audio = document.querySelectorAll("audio");
    expect(audio).toHaveLength(1);
    expect(audio[0].getAttribute("src")).toBe("songs/test/steps/chords.m4a");
    expect(audio[0].controls).toBe(false);
  });

  it("without a written line, takes the first sentence of what was decided", async () => {
    const song = fixtureSong();
    song.steps[0].chosen = { en: "Sevenths that lead home. They add colour.", ru: "Септаккорды. Они красят." };
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/song/test");
    expect(within(steps()[0]).getByText("Sevenths that lead home.")).toBeTruthy();
  });

  it("keeps a step usable when the whole song starts while it is loading", async () => {
    const aborts = new Map<HTMLMediaElement, (reason: unknown) => void>();
    vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(function (this: HTMLMediaElement) {
      Object.defineProperty(this, "paused", { value: false, configurable: true });
      fireEvent.play(this);
      return new Promise<void>((_, reject) => aborts.set(this, reject));
    });
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(function (this: HTMLMediaElement) {
      Object.defineProperty(this, "paused", { value: true, configurable: true });
      aborts.get(this)?.(new DOMException("interrupted", "AbortError"));
      fireEvent.pause(this);
    });
    await open("#/song/test");
    fireEvent.click(button("Listen: Chords"));
    fireEvent.click(button("Play"));
    await settle();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(button("Listen: Chords").disabled).toBe(false);
    vi.restoreAllMocks();
  });

  it.each([
    ["en", "“IV instead of V”, “Third”, and “Fourth”"],
    ["ru", "«IV вместо V», «Третий» и «Четвёртый»"],
  ])("names the versions by what they are, without letters (%s)", async (lang, list) => {
    localStorage.setItem("lang", lang);
    const song = fixtureSong();
    song.variants.push(
      { ...song.variants[1], id: "third", label: { en: "Third", ru: "Третий" } },
      { ...song.variants[1], id: "fourth", label: { en: "Fourth", ru: "Четвёртый" } },
    );
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/song/test");
    expect(screen.getByText((text) => text.endsWith(`${list}.`))).toBeTruthy();
    const keys = [...document.querySelectorAll(".version-key")];
    expect(keys.map((k) => k.textContent)).toEqual(
      song.variants.map((v) => v.label[lang as "en"]),
    );
    expect(keys.map((k) => k.getAttribute("aria-label"))).toEqual(keys.map((k) => k.textContent));
  });

  it("says what to do when no audio can be loaded", async () => {
    ctx.broken.add("band.m4a");
    ctx.broken.add("voice-original.m4a");
    ctx.broken.add("voice-dominant-iv.m4a");
    await open("#/song/test");
    expect(screen.getByRole("alert").textContent).toBe(
      "The song's audio could not be loaded. Reload the page; if that does not help, this site does not have the audio files.",
    );
  });

  it("is headed and named by the song's title when it has one", async () => {
    serve({ ...FILES, "songs/test/song.json": { ...fixtureSong(), title: { en: "Night museum", ru: "Ночной музей" } } });
    await open("#/song/test");
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("Night museum");
    expect(screen.getByText("The song, step by step")).toBeTruthy();
    expect(document.title).toBe("Night museum | Music theory playground");
  });

  it("plays the whole song, with a loop over chosen bars", async () => {
    await open("#/song/test");
    fireEvent.change(screen.getByLabelText("From bar"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("To bar"), { target: { value: "3" } });
    fireEvent.click(button("Loop these bars"));
    fireEvent.click(button("Play"));
    expect(ctx.live[0]).toMatchObject({ loop: true, loopStart: 2, loopEnd: 6 });
    fireEvent.click(button("Pause"));
    expect(ctx.live).toHaveLength(0);
  });

  it("does not offer an impossible loop", async () => {
    await open("#/song/test");
    fireEvent.change(screen.getByLabelText("From bar"), { target: { value: "3" } });
    fireEvent.change(screen.getByLabelText("To bar"), { target: { value: "2" } });
    expect(button("Loop these bars").disabled).toBe(true);
    expect(screen.getByText(/from 1 to 4/)).toBeTruthy();
  });

  it("leaves out the versions made for one lesson, and does not download them", async () => {
    const song = fixtureSong();
    song.variants[1].lesson_only = true;
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/song/test");
    expect(screen.queryByRole("button", { name: /IV instead of V/ })).toBeNull();
    fireEvent.click(button("Play"));
    expect(ctx.live.map((x) => x.buffer!.url).join()).not.toContain("dominant-iv");
  });

  it("says when there is no such song", async () => {
    await open("#/song/nope", { loaded: false });
    expect(screen.getByRole("alert").textContent).toContain("nope");
  });
});

describe("the credits page", () => {
  it("is linked from every page, and names the voice and the piano as their owners ask", async () => {
    for (const hash of ["", "#/lesson/dominant", "#/song/test"]) {
      await open(hash, { loaded: false });
      expect(screen.getByRole("link", { name: "Credits" }).getAttribute("href")).toBe("#/credits");
      cleanup();
    }
    await open("#/credits", { loaded: false });
    expect(document.title).toBe("Credits | Music theory playground");
    for (const line of ["Vocal: CHiAKi (DiffSinger)", "Guide Vocal: CHiAKi (DiffSinger)", "Salamander Grand Piano V3, Alexander Holm"])
      expect(screen.getByText(line)).toBeTruthy();
    expect(screen.getByRole("link", { name: "CC BY 3.0" }).getAttribute("href")).toBe("https://creativecommons.org/licenses/by/3.0/");
    expect(screen.getByText(/made with AI/)).toBeTruthy();
  });

  it("is in Russian on the Russian page", async () => {
    localStorage.setItem("lang", "ru");
    await open("#/credits", { loaded: false });
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("Авторы и лицензии");
    expect(screen.getByText(/с помощью искусственного интеллекта/)).toBeTruthy();
  });
});
