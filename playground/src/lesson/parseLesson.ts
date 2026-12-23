import { checker } from "../song/check";
import type { Lesson } from "../types";

/** Check a fetched lesson file against `types.ts`; throws one error listing every bad field. */
export function parseLesson(data: unknown): Lesson {
  const { need, each, record, bad, done } = checker("lesson");

  // One song, or one for each language.
  if (typeof record(data).song !== "string") need(data, "", "song", "text");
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
  if (record(data).listen_for !== undefined) need(data, "", "listen_for", "text");
  if (record(data).check !== undefined) need(data, "", "check", "text");
  if (record(data).check_answer !== undefined) {
    need(data, "", "check_answer", "text");
    if (record(data).check === undefined) bad.push("check_answer (without check)");
  }
  if (record(data).hide_chords !== undefined) need(data, "", "hide_chords", "boolean");
  if (record(data).labels !== undefined) {
    each(data, "", "labels", (label, at) => {
      for (const lang of ["en", "ru"]) need(label, at, lang, "string");
    });
    const labels = record(data).labels;
    if (Array.isArray(labels) && Array.isArray(variants) && labels.length !== variants.length) {
      bad.push("labels (one per variant)");
    }
  }
  each(data, "", "choices", (choice, at) => {
    if (record(choice).reply !== undefined) need(choice, at, "reply", "text");
    for (const lang of ["en", "ru"]) {
      const answer = need(choice, at, lang, "string");
      // A bare letter looks and reads like a version switch: say what is meant ("A sounds finished").
      if (typeof answer === "string" && [...answer.trim()].length < 3) bad.push(at + lang);
    }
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
