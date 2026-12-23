import { existsSync, readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { parseSong } from "../song/parseSong";
import fixture from "../test/fixtures/lesson-dominant.json";
import type { Lesson } from "../types";
import { parseLesson } from "./parseLesson";

const path = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));

/** `variants[0].chords[6].roman` -> that value of the song, as the exporter's `resolve` reads it. */
function resolve(song: unknown, from: string): unknown {
  return (from.match(/\w+/g) ?? []).reduce<unknown>((at, key) => (at as Record<string, unknown>)?.[key], song);
}

const published = path("../../public/lessons");
const lessons: [string, unknown][] = [
  ["the test lesson", fixture],
  ...(existsSync(published) ? readdirSync(published) : [])
    .filter((f) => f.endsWith(".json") && f !== "index.json")
    .map((f): [string, unknown] => [f, JSON.parse(readFileSync(`${published}/${f}`, "utf8"))]),
];

describe("parseLesson", () => {
  it("names bad fields", () => {
    const bad = { ...fixture, focus_bars: [8, 5], question: { en: "?" }, explanation: [{ claims: [{}] }] };
    expect(() => parseLesson(bad)).toThrow(/focus_bars.*question.*explanation\[0\]\.text.*claims\[0\]\.from/s);
  });

  it("refuses answers that are only a letter, which would read as version switches", () => {
    const bad = { ...fixture, choices: [{ en: "A", ru: "А" }, { en: "B sounds finished", ru: "B" }] };
    expect(() => parseLesson(bad)).toThrow(/choices\[0\]\.en.*choices\[0\]\.ru.*choices\[1\]\.ru/s);
  });

  it("checks the optional fields when they are there", () => {
    const bad = {
      ...fixture,
      listen_for: { en: "x" },
      labels: [{ en: "only one", ru: "один" }],
      choices: [{ ...fixture.choices[0], reply: { ru: "x" } }],
    };
    expect(() => parseLesson(bad)).toThrow(/listen_for.*labels.*choices\[0\]\.reply/s);
  });

  it("takes a song, or one for each language", () => {
    const song = { en: "umka-jazz-en", ru: "umka-jazz" };
    expect(parseLesson({ ...fixture, song }).song).toEqual(song);
    expect(() => parseLesson({ ...fixture, song: { en: "x" } })).toThrow(/song/);
    expect(() => parseLesson({ ...fixture, song: 3 })).toThrow(/song/);
  });

  it("takes `check_answer` only along with `check`, as text in both languages", () => {
    const check = { en: "Which one?", ru: "Какой?" };
    const check_answer = { en: "The first.", ru: "Первый." };
    expect(parseLesson({ ...fixture, check, check_answer }).check_answer).toEqual(check_answer);
    expect(() => parseLesson({ ...fixture, check: undefined, check_answer })).toThrow(/check_answer/);
    expect(() => parseLesson({ ...fixture, check, check_answer: { en: "x" } })).toThrow(/check_answer/);
  });

  it("takes `check` and `hide_chords`, and checks their types", () => {
    const good = { ...fixture, check: { en: "Listen again.", ru: "Послушайте ещё раз." }, hide_chords: true };
    expect(parseLesson(good)).toMatchObject({ hide_chords: true });
    expect(() => parseLesson({ ...fixture, check: { en: "x" }, hide_chords: "yes" })).toThrow(/check.*hide_chords/s);
  });

  it.each(lessons)("%s: has the right shape and every claim holds for its song", (_name, data) => {
    const lesson: Lesson = parseLesson(data);
    const ids = typeof lesson.song === "string" ? [lesson.song] : Object.values(lesson.song);
    expect(ids.length).toBeGreaterThan(0);
    for (const songId of ids) {
      const song = parseSong(JSON.parse(readFileSync(path(`../../public/songs/${songId}/song.json`), "utf8")));
      for (const id of lesson.variants) expect(song.variants.map((v) => v.id)).toContain(id);
      expect(lesson.focus_bars[1]).toBeLessThanOrEqual(song.bars);
      for (const claim of lesson.explanation.flatMap((block) => block.claims ?? [])) {
        expect(resolve(song, claim.from), `${songId} ${claim.from}`).toEqual(claim.value);
      }
    }
  });
});
