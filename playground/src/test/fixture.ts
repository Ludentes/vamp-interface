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
      band: { file: "band.m4a", length: 8 },
      voice: { file: `voice-${id}.m4a`, length: 8 },
    },
    checks: [],
  };
}

export function fixtureSong(): Song {
  return {
    bpm: 120,
    metre: "4/4",
    sections: [],
    bars: 4,
    variants: [variant("original", "Original", "Оригинал"), variant("dominant-iv", "IV instead of V", "IV вместо V")],
    steps: [],
  };
}
