import { quartersPerBar } from "../player/engine";
import type { Chord, Note, Variant, Song } from "../types";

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

/** Quarters a letter takes where the score is narrowest (about 36-42 px to a quarter), and the space kept. */
const LETTER_Q = 0.23;
const WIDE_LETTER_Q = 0.35;
const SPACE_Q = 0.1;

/**
 * Where each syllable of a segment (`from`, `length` in quarters) is written: at its note, pulled back inside
 * at the right edge, on the first of the lines where it runs into nothing.
 */
export function syllableRows<T extends { onset_q: number; syllable: string }>(items: T[], from: number, length: number) {
  const ends: number[] = [-Infinity, -Infinity, -Infinity];
  return items.map((item) => {
    const width = [...item.syllable].reduce((sum, c) => sum + (/[mw]/i.test(c) ? WIDE_LETTER_Q : LETTER_Q), 0);
    const at = Math.max(from, Math.min(item.onset_q, from + length - width));
    let row = ends.findIndex((end) => at >= end + SPACE_Q);
    if (row < 0) row = ends.indexOf(Math.min(...ends));
    ends[row] = at + width;
    return { ...item, at, row };
  });
}

/** The chords the score has on screen: those of the page around `positionQ`. */
export function chordsOnPage(song: Song, variant: Variant, positionQ: number, anchorQ: number): Chord[] {
  const perBar = quartersPerBar(song.metre);
  const from = pageStart(Math.min(positionQ, song.length_q - 0.001), perBar, anchorQ);
  const to = from + PAGE_BARS * perBar;
  return variant.chords.filter(
    (chord, i) => chord.onset_q < to && (variant.chords[i + 1]?.onset_q ?? song.length_q) > from,
  );
}
