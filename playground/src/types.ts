// The data the page reads: the design's *Data the page reads*.
// Times ending in `_q` are quarter notes from the start of the built song.

export type Lang = "en" | "ru";
export type Text = Record<Lang, string>;
export type Part = "band" | "voice";

export interface Stem {
  /** Relative to the folder that holds song.json. */
  file: string;
  /** Seconds of audio in the file; a clearly shorter decode counts as cut short. */
  length: number;
}

export interface Chord {
  onset_q: number;
  symbol: string;
  roman: string;
  function: string;
}

export interface Note {
  onset_q: number;
  dur_q: number;
  pitch: number;
  syllable: string;
  stressed: boolean;
}

export interface Variant {
  id: string;
  label: Text;
  changes: Record<string, unknown>;
  chords: Chord[];
  melody: Note[];
  stems: Record<Part, Stem>;
  checks: unknown[];
}

export interface Song {
  bpm: number;
  /** "4/4" */
  metre: string;
  sections: unknown[];
  bars: number;
  variants: Variant[];
  steps: unknown[];
}

/** `public/lessons/<id>.json`. Provisional until the lessons are written (Task 5). */
export interface Lesson {
  song: string;
  variants: string[];
  focus_bars: [number, number];
  question: Text;
  listening_question: Text;
  choices: Text[];
  explanation: { text: Text; from?: string; value?: unknown }[];
}
