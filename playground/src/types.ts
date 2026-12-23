// The data the page reads: the design's *Data the page reads*.
// Times ending in `_q` are quarter notes from the start of the built song.

export type Lang = "en" | "ru";
export type Text = Record<Lang, string>;
export type Part = "band" | "voice";

export interface Stem {
  /** Relative to the folder that holds song.json. */
  file: string;
  /** Seconds of audio in the file; a clearly shorter decode counts as cut short. */
  length_s: number;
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
  /** What the composer's validators say about this variant, in plain words. */
  checks: Text[];
}

export interface Section {
  name: string;
  onset_q: number;
}

export interface Song {
  id: string;
  /** Length of every variant, in quarters. */
  length_q: number;
  bpm: number;
  /** "4/4" */
  metre: string;
  sections: Section[];
  bars: number;
  variants: Variant[];
  steps: Step[];
}

/** One row of the song view: a pipeline step, what it chose, and what can be played after it. */
export interface Step {
  id: string;
  title: Text;
  chosen: Text;
  /** May be empty in both languages. */
  why: Text;
  alternatives: { what: Text; effect: Text }[];
  files: Stem[];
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
