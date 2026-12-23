import type { Song, Variant } from "../types";

// Hand-written after the design's *Data the page reads*: 4 bars of 4/4 at 120 bpm = 16 quarters = 8 s.
// The band file is shared by both variants; only the voice differs.
function variant(id: string, en: string, ru: string): Variant {
  return {
    id,
    label: { en, ru },
    changes: {},
    chords: [{ onset_q: 0, symbol: "Fm7", roman: "ii7", function: "predominant" }],
    melody: [{ onset_q: 0, dur_q: 1, pitch: 65, syllable: "мы", stressed: false }],
    stems: {
      band: { file: "band.m4a", length_s: 8 },
      voice: { file: `voice-${id}.m4a`, length_s: 8 },
    },
    checks: [{ en: "Bar 1: a clash.", ru: "Такт 1: трение." }],
  };
}

export function fixtureSong(): Song {
  return {
    id: "test",
    length_q: 16,
    bpm: 120,
    metre: "4/4",
    sections: [{ name: "A", onset_q: 0 }],
    bars: 4,
    variants: [variant("original", "Original", "Оригинал"), variant("dominant-iv", "IV instead of V", "IV вместо V")],
    steps: [
      {
        id: "chords",
        title: { en: "Chords", ru: "Аккорды" },
        chosen: { en: "Sevenths that lead home.", ru: "Септаккорды, которые ведут домой." },
        why: { en: "", ru: "" },
        alternatives: [{ what: { en: "Triads", ru: "Трезвучия" }, effect: { en: "Plainer.", ru: "Проще." } }],
        files: [{ file: "steps/chords.m4a", length_s: 8 }],
      },
    ],
  };
}
