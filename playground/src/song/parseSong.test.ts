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

  it("refuses a song with no variants", () => {
    expect(() => parseSong({ ...fixtureSong(), variants: [] })).toThrow(/variants/);
  });
});

// The exporter's own output, once it has been written.
const exported = fileURLToPath(new URL("../../public/songs/test-jazz/song.json", import.meta.url));

describe.skipIf(!existsSync(exported))("the exporter's test-jazz", () => {
  it("matches the page's types and has its stem files", () => {
    const song = parseSong(JSON.parse(readFileSync(exported, "utf8")));
    for (const variant of song.variants) {
      for (const stem of Object.values(variant.stems)) {
        const file = fileURLToPath(new URL(stem.file, `file://${exported}`));
        expect(existsSync(file), `${variant.id}: ${stem.file}`).toBe(true);
        expect(statSync(file).size).toBeGreaterThan(0);
      }
    }
  });
});
