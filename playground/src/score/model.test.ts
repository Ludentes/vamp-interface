import { describe, expect, it } from "vitest";
import { fixtureSong } from "../test/fixture";
import { chordAt, changedChords, movedNotes, chordLevel, pageStart, secondLine } from "./model";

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

  it("marks the chords that differ from any compared variant", () => {
    expect([...changedChords(a, [b])]).toEqual([4]);
    expect([...changedChords(b, [a])]).toEqual([4]);
    const c = { ...a, chords: [a.chords[0], a.chords[1], { ...a.chords[2], symbol: "Cm7" }] };
    expect([...changedChords(a, [b, c])]).toEqual([4, 8]);
    expect(changedChords(a, []).size).toBe(0);
  });

  // The second syllable is pushed late; the first is then longer, the third shorter.
  const pushed = {
    ...a,
    melody: [
      { ...a.melody[0], dur_q: 1.5 },
      { ...a.melody[1], onset_q: 1.5, dur_q: 2.5 },
      { ...a.melody[2], dur_q: 3 },
    ],
  };

  it("marks only the notes that really moved, with where they are in the other version", () => {
    expect([...movedNotes(pushed, [a])]).toEqual([[1, [a.melody[1]]]]);
    expect([...movedNotes(a, [pushed])]).toEqual([[1, [pushed.melody[1]]]]);
    expect(movedNotes(b, [a]).size).toBe(0);
  });

  it("marks a changed pitch", () => {
    const higher = { ...a, melody: [a.melody[0], { ...a.melody[1], pitch: 72 }, a.melody[2]] };
    expect([...movedNotes(higher, [a]).keys()]).toEqual([1]);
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

  it("puts a syllable on the second line when the one before it would run into it", () => {
    const at = (...items: [number, string][]) => secondLine(items.map(([onset_q, syllable]) => ({ onset_q, syllable })));
    expect(at([0, "вплан"], [1, "ше"])).toEqual([false, true]);
    expect(at([0, "всё"], [1, "во"])).toEqual([false, false]);
    expect(at([0, "мы"], [0.4, "вхо"], [0.8, "дим"])).toEqual([false, true, false]);
  });
});
