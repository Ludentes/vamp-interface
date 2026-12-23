import { checker } from "../song/check";
import type { Lesson } from "../types";

/** Check a fetched lesson file against `types.ts`; throws one error listing every bad field. */
export function parseLesson(data: unknown): Lesson {
  const { need, each, record, bad, done } = checker("lesson");

  need(data, "", "song", "string");
  const variants = need(data, "", "variants", "array");
  if (Array.isArray(variants) && (variants.length < 2 || variants.length > 3)) bad.push("variants (2 or 3)");
  const focus = record(data).focus_bars;
  if (
    !Array.isArray(focus) ||
    focus.length !== 2 ||
    !focus.every(Number.isInteger) ||
    !(focus[0] >= 1 && focus[0] <= focus[1])
  ) {
    bad.push("focus_bars");
  }
  for (const key of ["title", "question", "listening_question", "change_question"]) need(data, "", key, "text");
  each(data, "", "choices", (choice, at) => {
    for (const lang of ["en", "ru"]) need(choice, at, lang, "string");
  });
  each(data, "", "explanation", (block, at) => {
    need(block, at, "text", "text");
    if (record(block).claims === undefined) return;
    each(block, at, "claims", (claim, c) => {
      need(claim, c, "from", "string");
      if (!["string", "number", "boolean"].includes(typeof record(claim).value)) bad.push(`${c}value`);
    });
  });
  if (record(data).term !== undefined) {
    for (const key of ["name", "meaning"]) need(record(data).term, "term.", key, "text");
  }

  done();
  return data as Lesson;
}
