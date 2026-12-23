// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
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

describe("home", () => {
  it("offers the lessons by their questions, and the song", async () => {
    await open("", { loaded: false });
    expect(screen.getByRole("link", { name: /What does a dominant chord do/ }).getAttribute("href")).toBe(
      "#/lesson/dominant",
    );
    expect(screen.getByRole("link", { name: /step by step/i }).getAttribute("href")).toBe("#/song/test");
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

  it.each([["B"], ["I hear no difference"], ["Skip to the explanation"]])("explains after %s", async (answer) => {
    await open("#/lesson/dominant");
    const choices = screen.getByRole("group", { name: "Which one sounds finished?" });
    fireEvent.click(screen.getByText(answer, { selector: `#${choices.id} button` }));
    expect(screen.getByText(explanation)).toBeTruthy();
    expect(button("Version A: Original")).toBeTruthy();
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

  it("shows the current chord in words first, and marks what differs", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    expect(screen.getByTestId("now").textContent).toBe("Now: pull · V7 (Bb7)");
    const changed = document.querySelectorAll("[data-changed]");
    expect(changed).toHaveLength(1);
    expect(changed[0].textContent).toContain("pull");
    expect(changed[0].textContent).toContain("◆");
    key("2");
    expect(screen.getByTestId("now").textContent).toBe("Now: away · IVmaj7 (Abmaj7)");
    expect(screen.getByText(/Bar 2: a clash/)).toBeTruthy();
  });

  it("changes the whole song by choice", async () => {
    await open("#/lesson/dominant");
    fireEvent.click(button("Skip to the explanation"));
    fireEvent.click(screen.getByRole("radio", { name: "IV instead of V" }));
    expect(button("Version B: IV instead of V").getAttribute("aria-pressed")).toBe("true");
    expect(button("Back to bars 2–3")).toBeTruthy();
  });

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
