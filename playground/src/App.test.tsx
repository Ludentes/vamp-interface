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
    expect(button("Show chord names").getAttribute("aria-pressed")).toBe("true");
    expect(now()).toBe("Now: away · IVmaj7 (Abmaj7)");
    expect(screen.getAllByRole("group", { name: /^Bar/ })[0].textContent).toMatch(/IVmaj7/);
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
    expect(button(/^Version B/).getAttribute("aria-pressed")).toBe("true");
    expect(ctx.live[0]).toMatchObject({ loop: false, started: { offset: 0 } });
    expect(button("Back to bars 2–3")).toBeTruthy();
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

  it("says when there is no such lesson", async () => {
    await open("#/lesson/nope", { loaded: false });
    expect(screen.getByRole("alert").textContent).toContain("nope");
  });
});

describe("the song view", () => {
  it("shows each step's choice, with players only where there is audio", async () => {
    const song = fixtureSong();
    song.steps.push({ ...song.steps[0], id: "idea", title: { en: "Idea", ru: "Идея" }, files: [] });
    serve({ ...FILES, "songs/test/song.json": song });
    await open("#/song/test");
    expect(screen.getAllByText("Sevenths that lead home.")).toHaveLength(2);
    expect(screen.getAllByText("Triads")).toHaveLength(2);
    const audio = document.querySelectorAll("audio");
    expect(audio).toHaveLength(1);
    expect(audio[0].getAttribute("src")).toBe("songs/test/steps/chords.m4a");
    expect(audio[0].controls).toBe(false);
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

  it.each([["en", "B, C, and D"], ["ru", "B, C и D"]])(
    "lists the compared versions properly (%s)",
    async (lang, list) => {
      localStorage.setItem("lang", lang);
      const song = fixtureSong();
      song.variants.push({ ...song.variants[1], id: "third" }, { ...song.variants[1], id: "fourth" });
      serve({ ...FILES, "songs/test/song.json": song });
      await open("#/song/test");
      expect(screen.getByText(new RegExp(`${list}\\.$`))).toBeTruthy();
    },
  );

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

  it("says when there is no such song", async () => {
    await open("#/song/nope", { loaded: false });
    expect(screen.getByRole("alert").textContent).toContain("nope");
  });
});
