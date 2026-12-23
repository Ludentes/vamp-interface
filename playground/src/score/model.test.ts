import { describe, expect, it } from "vitest";
import { fixtureSong } from "../test/fixture";
import { chordAt, changedChords, changedNotes, chordLevel, pageStart } from "./model";

const [a, b] = fixtureSong().variants;

describe("the score model", () => {
  it("finds the chord sounding at a place", () => {
    expect(chordAt(a, 0)?.symbol).toBe("Fm7");
    expect(chordAt(a, 7.9)?.symbol).toBe("Bb7");
    expect(chordAt(a, 99)?.symbol).toBe("Ebmaj7");
  });

  it("puts home lowest and the pull highest", () => {
    expect(["T", "S", "D", "colour"].map(chordLevel)).toEqual([0, 1, 2, 1]);
  });

  it("marks the chords that differ from the compared variant", () => {
    expect([...changedChords(a, b)]).toEqual([4]);
    expect([...changedChords(b, a)]).toEqual([4]);
    expect(changedChords(a, undefined).size).toBe(0);
  });

  it("marks notes whose time, length or pitch differ", () => {
    const moved = { ...b, melody: [b.melody[0], { ...b.melody[1], onset_q: 1.5, dur_q: 2.5 }, b.melody[2]] };
    expect([...changedNotes(moved, a)]).toEqual([1.5]);
    expect(changedNotes(b, a).size).toBe(0);
  });

  it("turns pages of four bars, lined up with the focus bars", () => {
    const page = (q: number, anchor: number) => pageStart(q, 4, anchor);
    expect(page(0, 0)).toBe(0);
    expect(page(17, 0)).toBe(16);
    expect(page(16, 16)).toBe(16);
    expect(page(31.9, 16)).toBe(16);
    expect(page(33, 16)).toBe(32);
    expect(page(3, 20)).toBe(0); // before the focus bars: never a negative page
  });
});
