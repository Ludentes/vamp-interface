// @vitest-environment jsdom
import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { FakeContext } from "../test/fakeAudio";
import { fixtureSong } from "../test/fixture";
import { usePlayer } from "./usePlayer";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("keeps the volumes when the song changes", async () => {
  const contexts: FakeContext[] = [];
  vi.stubGlobal("AudioContext", function () {
    const context = new FakeContext();
    contexts.push(context);
    vi.stubGlobal("fetch", context.fetch);
    return Object.assign(context, { close: async () => {} });
  });
  const settle = () => act(() => new Promise<void>((r) => setTimeout(r, 0)));
  const { result, rerender } = renderHook(({ song }) => usePlayer(song, ""), {
    initialProps: { song: fixtureSong() },
  });
  await settle();
  act(() => result.current.setVolume("voice", 0.4));
  rerender({ song: fixtureSong() });
  await settle();
  act(() => result.current.engine!.play());
  expect(contexts).toHaveLength(2);
  expect(contexts[1].level("voice-original.m4a")).toBeCloseTo(0.4);
  expect(result.current.volume.voice).toBe(0.4);
});
