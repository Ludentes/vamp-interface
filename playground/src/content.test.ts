import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { stepLine, STEP_LINES } from "./content/stepLines";
import { parseSong } from "./song/parseSong";

// The lines are written by hand for the real song. This fails when the song no longer says what they say.
describe("the written step lines", () => {
  const song = parseSong(JSON.parse(readFileSync("public/songs/umka-jazz/song.json", "utf8")));

  it("cover every step of the song and still agree with it", () => {
    for (const step of song.steps) {
      const written = STEP_LINES[song.id][step.id];
      expect(written, step.id).toBeTruthy();
      expect(step.chosen.en, step.id).toContain(written.from);
      expect(stepLine(song.id, step), step.id).toEqual(step.summary ?? written);
    }
  });

  it("are dropped when the text they summarise has changed", () => {
    const step = { ...song.steps[1], chosen: { en: "The verses moved to A minor. More.", ru: "Куплеты в ля миноре. Ещё." } };
    expect(stepLine(song.id, step)).toEqual({ en: "The verses moved to A minor.", ru: "Куплеты в ля миноре." });
  });
});
