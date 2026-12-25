import { existsSync, readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { fixtureSong } from "../test/fixture";
import { parseSong } from "./parseSong";

describe("parseSong", () => {
  it("accepts the design's data", () => {
    expect(parseSong(fixtureSong())).toEqual(fixtureSong());
  });

  it("names every field that is absent or of the wrong type", () => {
    const song = JSON.parse(JSON.stringify(fixtureSong()));
    delete song.variants[0].chords[0].roman;
    song.variants[1].stems.voice.length_s = "8";
    song.bpm = undefined;
    expect(() => parseSong(song)).toThrow(
      /bpm.*variants\[0\]\.chords\[0\]\.roman.*variants\[1\]\.stems\.voice\.length_s/s,
    );
  });

  it("takes a finished recording, which has no voice of its own, but no version without a band", () => {
    const song = JSON.parse(JSON.stringify(fixtureSong()));
    delete song.variants[0].stems.voice;
    song.variants[1].lesson_only = true;
    expect(parseSong(song).variants[0].stems.voice).toBeUndefined();
    delete song.variants[0].stems.band;
    song.variants[1].lesson_only = "yes";
    expect(() => parseSong(song)).toThrow(/variants\[0\]\.stems\.band.*variants\[1\]\.lesson_only/s);
  });

  it("checks plain labels, arrivals and rub marks", () => {
    const song = JSON.parse(JSON.stringify(fixtureSong()));
    delete song.variants[0].chords[0].plain;
    song.variants[0].chords[1].arrival = { role: "approach", key: "Eb" };
    delete song.variants[1].checks[0].new;
    expect(() => parseSong(song)).toThrow(
      /chords\[0\]\.plain.*chords\[1\]\.arrival\.roman.*checks\[0\]\.new/s,
    );
  });

  it("takes a title or none, but not half of one", () => {
    expect(parseSong({ ...fixtureSong(), title: { en: "A song", ru: "Песня" } }).title?.en).toBe("A song");
    expect(() => parseSong({ ...fixtureSong(), title: "A song" })).toThrow(/title/);
  });

  it("checks the steps", () => {
    const song = JSON.parse(JSON.stringify(fixtureSong()));
    delete song.steps[0].why;
    song.steps[0].alternatives[0].effect = "plain";
    song.steps[0].files[0].length_s = null;
    expect(() => parseSong(song)).toThrow(
      /steps\[0\]\.why.*steps\[0\]\.alternatives\[0\]\.effect.*steps\[0\]\.files\[0\]\.length_s/s,
    );
  });

  it("takes a step's summary or none, but not half of one", () => {
    const song = JSON.parse(JSON.stringify(fixtureSong()));
    song.steps[0].summary = { en: "Short.", ru: "Коротко." };
    expect(parseSong(song).steps[0].summary?.en).toBe("Short.");
    song.steps[0].summary = { en: "Short." };
    expect(() => parseSong(song)).toThrow(/steps\[0\]\.summary/);
  });

  it("refuses a song with no variants", () => {
    expect(() => parseSong({ ...fixtureSong(), variants: [] })).toThrow(/variants/);
  });
});

// The exporter's own output. song.json is tracked; its audio is git-ignored.
const exported = fileURLToPath(new URL("../../public/songs/test-jazz/song.json", import.meta.url));
const read = () => parseSong(JSON.parse(readFileSync(exported, "utf8")));
const files = () => {
  const song = read();
  const stems = song.variants.flatMap((v) => Object.values(v.stems));
  return [...stems, ...song.steps.flatMap((s) => s.files)].map((s) => fileURLToPath(new URL(s.file, `file://${exported}`)));
};

describe("the exporter's test-jazz", () => {
  it("matches the page's types", () => {
    expect(read().variants.length).toBeGreaterThan(1);
  });

  it.skipIf(!files().every((f) => existsSync(f)))("has audio that is not empty", () => {
    for (const file of files()) expect(statSync(file).size, file).toBeGreaterThan(0);
  });
});
