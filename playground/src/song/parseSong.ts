import type { Song } from "../types";
import { checker } from "./check";

/** Check a fetched song.json against `types.ts`; throws one error listing every bad field. */
export function parseSong(data: unknown): Song {
  const { need, each, record, bad, done } = checker("song.json");

  need(data, "", "id", "string");
  if (record(data).language !== undefined) need(data, "", "language", "string");
  if (record(data).title !== undefined) need(data, "", "title", "text");
  need(data, "", "length_q", "number");
  need(data, "", "bpm", "number");
  need(data, "", "metre", "string");
  need(data, "", "bars", "number");
  each(data, "", "sections", (section, at) => {
    need(section, at, "name", "string");
    need(section, at, "onset_q", "number");
  });
  each(data, "", "steps", (step, at) => {
    need(step, at, "id", "string");
    for (const key of ["title", "chosen", "why", "sound"]) need(step, at, key, "text");
    if (record(step).summary !== undefined) need(step, at, "summary", "text");
    each(step, at, "alternatives", (alternative, a) => {
      need(alternative, a, "what", "text");
      need(alternative, a, "effect", "text");
    });
    each(step, at, "files", (file, f) => {
      need(file, f, "file", "string");
      need(file, f, "length_s", "number");
    });
  });
  each(data, "", "variants", (variant, at) => {
    need(variant, at, "id", "string");
    need(variant, at, "label", "text");
    need(variant, at, "changes", "object");
    each(variant, at, "checks", (check, c) => {
      for (const lang of ["en", "ru"]) need(check, c, lang, "string");
      need(check, c, "new", "boolean");
    });
    each(variant, at, "chords", (chord, c) => {
      need(chord, c, "onset_q", "number");
      need(chord, c, "symbol", "string");
      need(chord, c, "roman", "string");
      need(chord, c, "function", "string");
      need(chord, c, "plain", "text");
      if (record(chord).arrival !== undefined) {
        for (const key of ["role", "key", "roman"]) need(record(chord).arrival, `${c}arrival.`, key, "string");
      }
    });
    each(variant, at, "melody", (note, n) => {
      need(note, n, "onset_q", "number");
      need(note, n, "dur_q", "number");
      need(note, n, "pitch", "number");
      need(note, n, "syllable", "string");
      need(note, n, "stressed", "boolean");
    });
    const stems = need(variant, at, "stems", "object");
    if (record(variant).lesson_only !== undefined) need(variant, at, "lesson_only", "boolean");
    for (const part of ["band", "voice"]) {
      if (part === "voice" && record(stems).voice === undefined) continue; // a finished recording
      const stem = need(stems, `${at}stems.`, part, "object");
      need(stem, `${at}stems.${part}.`, "file", "string");
      need(stem, `${at}stems.${part}.`, "length_s", "number");
    }
  });
  const variants = record(data).variants;
  if (Array.isArray(variants) && variants.length === 0) bad.push("variants (empty)");

  done();
  return data as Song;
}
