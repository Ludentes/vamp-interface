// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { FakeContext } from "./test/fakeAudio";
import { fixtureSong } from "./test/fixture";

let ctx: FakeContext;
let release: () => void;

/** song.json answers at once; stems wait for `release`, so the loading state can be seen. */
function serve(song: unknown, status = 200) {
  const gate = new Promise<void>((resolve) => (release = resolve));
  vi.stubGlobal("fetch", async (url: string) => {
    if (url.endsWith("song.json")) return { ok: status === 200, status, json: async () => song };
    await gate;
    return ctx.fetch(url);
  });
}

const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>("button", { name });
const settle = () => act(() => new Promise<void>((r) => setTimeout(r, 0)));

beforeEach(() => {
  ctx = new FakeContext();
  vi.stubGlobal("AudioContext", function () {
    return Object.assign(ctx, { close: async () => {} });
  });
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  history.replaceState(null, "", "/");
});

describe("the player screen", () => {
  it("says it is loading and keeps play and variants disabled until then", async () => {
    serve(fixtureSong());
    render(<App />);
    await settle();
    expect(screen.getByRole("status").textContent).toContain("Loading");
    expect(button("Play").disabled).toBe(true);
    expect(button("IV instead of V").disabled).toBe(true);
    release();
    await settle();
    expect(button("Play").disabled).toBe(false);
    expect(button("IV instead of V").disabled).toBe(false);
  });

  it("plays, switches and pauses", async () => {
    serve(fixtureSong());
    render(<App />);
    await settle();
    release();
    await settle();
    fireEvent.click(button("Play"));
    fireEvent.click(button("IV instead of V"));
    expect(button("IV instead of V").getAttribute("aria-pressed")).toBe("true");
    expect(ctx.level("voice-dominant-iv.m4a")).toBe(1);
    fireEvent.click(button("Pause"));
    expect(ctx.live).toHaveLength(0);
  });

  it("disables a variant whose stem failed and says so", async () => {
    ctx.broken.add("voice-dominant-iv.m4a");
    serve(fixtureSong());
    render(<App />);
    await settle();
    release();
    await settle();
    expect(button("IV instead of V").disabled).toBe(true);
    expect(screen.getByRole("alert").textContent).toContain("IV instead of V");
    expect(button("Original").disabled).toBe(false);
  });

  it("loops a range of bars", async () => {
    serve(fixtureSong());
    render(<App />);
    await settle();
    release();
    await settle();
    fireEvent.change(screen.getByLabelText("From bar"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("To bar"), { target: { value: "3" } });
    fireEvent.click(button("Loop these bars"));
    fireEvent.click(button("Play"));
    expect(ctx.live[0]).toMatchObject({ loop: true, loopStart: 2, loopEnd: 6 });
  });

  it("does not offer an impossible loop", async () => {
    serve(fixtureSong());
    render(<App />);
    await settle();
    release();
    await settle();
    fireEvent.change(screen.getByLabelText("From bar"), { target: { value: "3" } });
    fireEvent.change(screen.getByLabelText("To bar"), { target: { value: "2" } });
    expect(button("Loop these bars").disabled).toBe(true);
    expect(screen.getByText(/from 1 to 4/)).toBeTruthy();
  });

  it("is in Russian on request", async () => {
    serve(fixtureSong());
    render(<App />);
    await settle();
    release();
    await settle();
    fireEvent.click(button("Русский"));
    expect(button("Играть").disabled).toBe(false);
    expect(button("IV вместо V")).toBeTruthy();
    expect(document.documentElement.lang).toBe("ru");
  });

  it("says when there is no such song", async () => {
    history.replaceState(null, "", "/?song=nope");
    serve(null, 404);
    render(<App />);
    await settle();
    expect(screen.getByRole("alert").textContent).toContain("nope");
  });
});
