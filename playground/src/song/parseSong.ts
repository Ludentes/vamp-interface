import type { Song } from "../types";

type Kind = "string" | "number" | "boolean" | "object" | "text" | "array";

/** Check a fetched song.json against `types.ts`; throws one error listing every bad field. */
export function parseSong(data: unknown): Song {
  const bad: string[] = [];
  const record = (v: unknown): Record<string, unknown> =>
    v !== null && typeof v === "object" ? (v as Record<string, unknown>) : {};

  const need = (owner: unknown, path: string, key: string, kind: Kind) => {
    const v = record(owner)[key];
    const ok =
      kind === "array"
        ? Array.isArray(v)
        : kind === "object"
          ? v !== null && typeof v === "object" && !Array.isArray(v)
          : kind === "text"
            ? typeof record(v).en === "string" && typeof record(v).ru === "string"
            : typeof v === kind;
    if (!ok) bad.push(path + key);
    return v;
  };
  const each = (owner: unknown, path: string, key: string, check: (item: unknown, path: string) => void) => {
    const list = need(owner, path, key, "array");
    if (Array.isArray(list)) list.forEach((item, i) => check(item, `${path}${key}[${i}].`));
  };

  need(data, "", "id", "string");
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
    for (const key of ["title", "chosen", "why"]) need(step, at, key, "text");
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
    });
    each(variant, at, "chords", (chord, c) => {
      need(chord, c, "onset_q", "number");
      need(chord, c, "symbol", "string");
      need(chord, c, "roman", "string");
      need(chord, c, "function", "string");
    });
    each(variant, at, "melody", (note, n) => {
      need(note, n, "onset_q", "number");
      need(note, n, "dur_q", "number");
      need(note, n, "pitch", "number");
      need(note, n, "syllable", "string");
      need(note, n, "stressed", "boolean");
    });
    const stems = need(variant, at, "stems", "object");
    for (const part of ["band", "voice"]) {
      const stem = need(stems, `${at}stems.`, part, "object");
      need(stem, `${at}stems.${part}.`, "file", "string");
      need(stem, `${at}stems.${part}.`, "length_s", "number");
    }
  });
  const variants = record(data).variants;
  if (Array.isArray(variants) && variants.length === 0) bad.push("variants (empty)");

  if (bad.length) throw new Error(`song.json: bad or missing ${bad.join(", ")}`);
  return data as Song;
}
