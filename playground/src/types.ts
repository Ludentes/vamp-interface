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
  /** The word for beginners: home, away, pull... Shown before the numeral. */
  plain: Text;
  /** Only on the chords of a way home; `key` and `roman` are the home chord's. */
  arrival?: { role: string; key: string; roman: string };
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
  /** A finished recording has no voice of its own: it is all in `band`. */
  stems: { band: Stem; voice?: Stem };
  /** Made for a lesson: the song page leaves it out. */
  lesson_only?: boolean;
  /** What the composer's validators say about this variant, in plain words. */
  checks: Check[];
}

export interface Check extends Text {
  /** The original song does not have this rub. */
  new: boolean;
}

export interface Section {
  name: string;
  onset_q: number;
}

export interface Song {
  id: string;
  /** The language it is sung in; a song that names none is in Russian. */
  language?: string;
  /** The song's name; older exports have none. */
  title?: Text;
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
  /** One line of what was decided, for the song view. */
  summary?: Text;
  chosen: Text;
  /** May be empty in both languages. */
  why: Text;
  /** May be empty in both languages. */
  sound: Text;
  alternatives: { what: Text; effect: Text }[];
  files: Stem[];
}

/** A song id, or one for each language of the page. */
export type SongRef = string | Record<Lang, string>;

/** `public/lessons/<id>.json`; `public/lessons/index.json` lists the ids. Described in ../README.md. */
export interface Lesson {
  song: SongRef;
  /** Two or three variant ids of the song: A, B, C in this order. */
  variants: string[];
  /** First and last bar (counted from 1, intro included) where the difference is. */
  focus_bars: [number, number];
  /** Names the browser tab. */
  title: Text;
  question: Text;
  /** Said before Play: what to attend to, without giving the answer away. */
  listen_for?: Text;
  /** One per variant, in order, meaning first; shown after the answer instead of the song's own labels. */
  labels?: Text[];
  listening_question: Text;
  /** Answers to the listening question; none is marked right, but each may get a reply. */
  choices: (Text & { reply?: Text })[];
  explanation: { text: Text; claims?: Claim[] }[];
  term?: { name: Text; meaning: Text };
  /** Heading of "change it yourself". */
  change_question: Text;
  /** A last task by ear: a step "Try your ear" with a button that plays the whole song. */
  check?: Text;
  /** The answer to `check`, shown on request. Only with `check`. */
  check_answer?: Text;
  /** Leave the chords out of the score, for a lesson that is not about them. */
  hide_chords?: boolean;
}

/** A fact an explanation states: `from` is a path in song.json, such as `variants[0].chords[6].roman`. */
export interface Claim {
  from: string;
  value: string | number | boolean;
}
