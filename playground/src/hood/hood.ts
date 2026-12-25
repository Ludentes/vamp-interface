// The files of "Under the hood": texts written by hand, numbers exported by pipeline/export_hood.py.
import { checker } from "../song/check";
import type { Claim, Lang, Song, Text } from "../types";

export type Block = Text & { claims?: Claim[] };
/** Layer and head, both counted from 0. */
export type HeadId = [number, number];
type Letter = "A" | "B" | "C";

export interface WordsPage {
  title: Text;
  question: Text;
  intro: Block[];
  listening_question: Text;
  choices: (Text & { reply: Block })[];
  labels: Text[];
  reveal: Block[];
  numbers: Block[];
  map: Block[];
  after_map: Block[];
  limits: Block[];
  llm: Block;
  check: Text;
  check_answer: Block;
}

export interface Token {
  text: string;
  kind: "piece" | "stress" | "mark" | "header" | "caption" | "end" | "voice";
  /** The sung word it belongs to. */
  word?: string;
  /** Our word once more, later in the lyrics. */
  again?: boolean;
}

/** What one head looks at over our word: percent of its attention. */
export interface Look {
  /** Token index and share, the largest first. */
  top: [number, number][];
  /** On the word while it is sung, and while other words are. */
  now: number;
  other: number;
}

export interface Heads {
  layers: number;
  per_layer: number;
  total: number;
  /** share[layer][head]: percent of attention on the word being sung, averaged over the song's words. */
  share: number[][];
  looks: Look[];
  tokens: Record<string, Token>;
  off: { B: HeadId[]; C: HeadId[] };
}

export interface WordsData {
  songs: { id: "jazz-ru" | "blues-ru" | "jazz-en"; words: Record<Letter, number>; tune: Record<Letter, number>; shuffled: number }[];
  heads: Heads;
  versions: { id: Letter; file: string; length_s: number }[];
}

export interface StartPage {
  title: Text;
  question: Text;
  intro: Block[];
  path: { title: Text; text: Block; page?: string }[];
  shared: Block[];
  different: Block[];
}

export interface StartData {
  word_s: [number, number];
  seconds: number;
}

export function parseWordsPage(data: unknown): WordsPage {
  const { need, each, done } = checker("hood/words.json");
  for (const key of ["title", "question", "listening_question", "llm", "check", "check_answer"]) need(data, "", key, "text");
  each(data, "", "choices", (choice, at) => need(choice, at, "reply", "text"));
  for (const key of ["intro", "labels", "reveal", "numbers", "map", "after_map", "limits"]) need(data, "", key, "array");
  done();
  return data as WordsPage;
}

export function parseWordsData(data: unknown): WordsData {
  const { need, each, bad, done } = checker("hood/words.data.json");
  each(data, "", "songs", (song, at) => {
    for (const key of ["words", "tune"]) need(song, at, key, "object");
    need(song, at, "shuffled", "number");
  });
  each(data, "", "versions", (version, at) => {
    need(version, at, "file", "string");
    need(version, at, "length_s", "number");
  });
  const heads = need(data, "", "heads", "object") as Heads;
  for (const key of ["share", "looks"]) need(heads, "heads.", key, "array");
  for (const key of ["off", "tokens"]) need(heads, "heads.", key, "object");
  done();
  if (heads.looks.length !== heads.layers * heads.per_layer) bad.push("heads.looks (one per head)");
  done();
  return data as WordsData;
}

export function parseStartPage(data: unknown): StartPage {
  const { need, each, done } = checker("hood/start.json");
  for (const key of ["title", "question"]) need(data, "", key, "text");
  each(data, "", "path", (stop, at) => {
    for (const key of ["title", "text"]) need(stop, at, key, "text");
  });
  for (const key of ["intro", "shared", "different"]) need(data, "", key, "array");
  done();
  return data as StartPage;
}

export function parseStartData(data: unknown): StartData {
  const { need, done } = checker("hood/start.data.json");
  need(data, "", "word_s", "array");
  need(data, "", "seconds", "number");
  done();
  return data as StartData;
}

/** The player plays songs counted in quarters: at 60 a minute a quarter is a second. */
export function asSong(versions: WordsData["versions"]): Song {
  const length = Math.min(...versions.map((v) => v.length_s));
  return {
    id: "hood-words",
    length_q: length,
    bpm: 60,
    metre: "4/4",
    sections: [],
    bars: Math.ceil(length / 4),
    variants: versions.map(({ id, file, length_s }) => ({
      id,
      label: { en: id, ru: id },
      changes: {},
      chords: [],
      melody: [],
      stems: { band: { file, length_s } },
      checks: [],
    })),
    steps: [],
  };
}

/** 76 %, 0.8 %, 6,5 %: whole numbers from ten up, one decimal below. */
export const percent = (value: number, lang: Lang) =>
  `${value.toLocaleString(lang, { maximumFractionDigits: value < 10 ? 1 : 0 })}\u00a0%`;
