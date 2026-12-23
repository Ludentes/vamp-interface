// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { StepAudio } from "./StepAudio";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const setup = () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(async function (this: HTMLMediaElement) {
    fireEvent.play(this);
  });
  const onPlay = vi.fn();
  render(<StepAudio src="songs/x/steps/a.m4a" name="Chords" seconds={76} lang="en" onPlay={onPlay} />);
  return { play, onPlay, audio: document.querySelector("audio")! };
};

it("is a player in the page's own style, with its length before anything is fetched", () => {
  const { play, onPlay, audio } = setup();
  expect(audio.controls).toBe(false);
  expect(screen.getByText("0:00 of 1:16")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Listen: Chords" }));
  expect(play).toHaveBeenCalled();
  expect(onPlay).toHaveBeenCalledWith(audio);
  expect(screen.getByRole("button", { name: "Pause: Chords" })).toBeTruthy();
});

it("says so when the file cannot be played", () => {
  const { audio } = setup();
  fireEvent.error(audio);
  expect(screen.getByRole("alert").textContent).toContain("could not be played");
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Listen: Chords" }).disabled).toBe(true);
});
