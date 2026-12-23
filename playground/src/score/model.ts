import type { Chord, Note, Variant } from "../types";

export const PAGE_BARS = 4;

/** How far from home a chord sits: 0 home, 1 away, 2 pull. The score draws it as a height. */
export function chordLevel(fn: string): 0 | 1 | 2 {
  return fn === "T" ? 0 : fn === "D" ? 2 : 1;
}

export function chordAt(variant: Variant, q: number): Chord | undefined {
  return variant.chords.findLast((c) => c.onset_q <= q) ?? variant.chords[0];
}

/** Onsets of the chords that some compared variant does not have there. */
export function changedChords(variant: Variant, others: Variant[]): Set<number> {
  const changed = new Set<number>();
  for (const other of others) {
    const same = new Set(other.chords.map((c) => `${c.onset_q}:${c.symbol}`));
    for (const c of variant.chords) if (!same.has(`${c.onset_q}:${c.symbol}`)) changed.add(c.onset_q);
  }
  return changed;
}

/** Onsets closer than this (in quarters) are the same place: a swung off-beat is 0.6 away. */
const MOVED_Q = 0.1;

/** The same sung note in another version: the variants keep the syllables, so usually the same index. */
function counterpart(note: Note, index: number, other: Variant): Note | undefined {
  if (other.melody[index]?.syllable === note.syllable) return other.melody[index];
  const same = other.melody.filter((n) => n.syllable === note.syllable);
  return same.sort((x, y) => Math.abs(x.onset_q - note.onset_q) - Math.abs(y.onset_q - note.onset_q))[0];
}

/**
 * The notes that start at another time or have another pitch than in a compared variant, by index, each with
 * where it is there. A note that only became longer or shorter has not moved.
 */
export function movedNotes(variant: Variant, others: Variant[]): Map<number, Note[]> {
  const moved = new Map<number, Note[]>();
  variant.melody.forEach((note, i) => {
    for (const other of others) {
      const there = counterpart(note, i, other);
      if (there && there.pitch === note.pitch && Math.abs(there.onset_q - note.onset_q) <= MOVED_Q) continue;
      moved.set(i, [...(moved.get(i) ?? []), ...(there ? [there] : [])]);
    }
  });
  return moved;
}

/** First quarter of the four-bar page holding `q`; pages line up with `anchorQ`. */
export function pageStart(q: number, perBar: number, anchorQ: number): number {
  const length = PAGE_BARS * perBar;
  return Math.max(0, anchorQ + Math.floor((q - anchorQ) / length) * length);
}

/** Which syllables go on the second line: those the one before, on the first line, would run into. */
export function secondLine(items: { onset_q: number; syllable: string }[]): boolean[] {
  let low = false;
  return items.map((item, i) => {
    const before = items[i - 1];
    // A letter takes about a fifth of a quarter at the narrowest score.
    low = i > 0 && !low && item.onset_q - before.onset_q < before.syllable.length * 0.22 + 0.15;
    return low;
  });
}
