import type { Chord, Note, Variant } from "../types";

export const PAGE_BARS = 4;

/** How far from home a chord sits: 0 home, 1 away, 2 pull. The score draws it as a height. */
export function chordLevel(fn: string): 0 | 1 | 2 {
  return fn === "T" ? 0 : fn === "D" ? 2 : 1;
}

export function chordAt(variant: Variant, q: number): Chord | undefined {
  return variant.chords.findLast((c) => c.onset_q <= q) ?? variant.chords[0];
}

/** Onsets of the chords that the compared variant does not have there. */
export function changedChords(variant: Variant, other: Variant | undefined): Set<number> {
  if (!other) return new Set();
  const same = new Set(other.chords.map((c) => `${c.onset_q}:${c.symbol}`));
  return new Set(variant.chords.filter((c) => !same.has(`${c.onset_q}:${c.symbol}`)).map((c) => c.onset_q));
}

const noteKey = (n: Note) => `${n.onset_q}:${n.dur_q}:${n.pitch}`;

/** Onsets of the notes whose time, length or pitch the compared variant does not have. */
export function changedNotes(variant: Variant, other: Variant | undefined): Set<number> {
  if (!other) return new Set();
  const same = new Set(other.melody.map(noteKey));
  return new Set(variant.melody.filter((n) => !same.has(noteKey(n))).map((n) => n.onset_q));
}

/** First quarter of the four-bar page holding `q`; pages line up with `anchorQ`. */
export function pageStart(q: number, perBar: number, anchorQ: number): number {
  const length = PAGE_BARS * perBar;
  return Math.max(0, anchorQ + Math.floor((q - anchorQ) / length) * length);
}
