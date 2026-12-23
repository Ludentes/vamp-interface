import type { Chord, Song, Variant } from "../types";

const PLAIN = { T: { en: "home", ru: "дом" }, S: { en: "away", ru: "в пути" }, D: { en: "pull", ru: "тяга" } };

function chord(onset_q: number, symbol: string, roman: string, fn: "T" | "S" | "D"): Chord {
  return { onset_q, symbol, roman, function: fn, plain: PLAIN[fn] };
}

// Hand-written after the design's *Data the page reads*: 4 bars of 4/4 at 120 bpm = 16 quarters = 8 s.
// The band file is shared by both variants; only the voice differs.
function variant(id: string, en: string, ru: string): Variant {
  return {
    id,
    label: { en, ru },
    changes: {},
    chords: [
      chord(0, "Fm7", "ii7", "S"),
      id === "original" ? chord(4, "Bb7", "V7", "D") : chord(4, "Abmaj7", "IVmaj7", "S"),
      chord(8, "Ebmaj7", "Imaj7", "T"),
    ],
    melody: [
      { onset_q: 0, dur_q: 1, pitch: 65, syllable: "мы", stressed: false },
      { onset_q: 1, dur_q: 3, pitch: 67, syllable: "вхо", stressed: true },
      { onset_q: 4, dur_q: 4, pitch: 65, syllable: "_", stressed: false },
    ],
    stems: {
      band: { file: "band.m4a", length_s: 8 },
      voice: { file: `voice-${id}.m4a`, length_s: 8 },
    },
    checks: id === "original" ? [] : [{ en: "Bar 2: a clash.", ru: "Такт 2: трение.", new: true }],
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
        sound: { en: "", ru: "" },
        alternatives: [{ what: { en: "Triads", ru: "Трезвучия" }, effect: { en: "Plainer.", ru: "Проще." } }],
        files: [{ file: "steps/chords.m4a", length_s: 8 }],
      },
    ],
  };
}
