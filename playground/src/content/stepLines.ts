import type { Step, Text } from "../types";

/**
 * One line of what was decided at each step, for songs whose song.json has no `summary` yet.
 * `from` is a piece of the step's English `chosen` text that the line rests on: if the song no longer
 * says it, the line is not shown.
 */
export const STEP_LINES: Record<string, Record<string, Text & { from: string }>> = {
  "umka-jazz": {
    idea_and_form: {
      from: "the same tune with new words, a different middle, and the verse again",
      en: "A museum gets ready for guests with the Umka system: a verse, a second verse to the same tune, a different middle, the verse again.",
      ru: "Музей готовится к гостям, ему помогает система Умка: куплет, второй куплет на ту же мелодию, середина и снова куплет.",
    },
    key_and_chords: {
      from: "The verses are in E minor",
      en: "Verses in E minor, the middle in G major.",
      ru: "Куплеты в ми миноре, середина в соль мажоре.",
    },
    rhythm_picture: {
      from: "its stressed syllable keeps shifting",
      en: "Swing, with a stressed syllable that keeps moving in the first half of each verse line.",
      ru: "Свинг; в первой половине каждой строки куплета ударный слог всё время сдвигается.",
    },
    lyrics: {
      from: "Short phrases, the way people talk",
      en: "Short spoken phrases, fitted to a rhythm that was already decided.",
      ru: "Короткие разговорные фразы, подогнанные под уже готовый ритм.",
    },
    melody: {
      from: "two notes, high then low",
      en: "A tune built from pairs of notes: first a high one, then a low one.",
      ru: "Мелодия сложена из пар нот: сначала высокая, потом низкая.",
    },
    checks: {
      from: "a computer went through the written song",
      en: "A computer checked the written song syllable by syllable before anyone sang.",
      ru: "Ещё до пения компьютер проверил ноты и слова песни по слогам.",
    },
    band: {
      from: "a piano and drums",
      en: "A small swing band: piano and drums.",
      ru: "Маленький свинговый ансамбль: фортепиано и ударные.",
    },
    voice: {
      from: "A synthetic singer",
      en: "A synthetic singer: a sketch, not a performance.",
      ru: "Поющая программа: набросок, а не исполнение.",
    },
    sung_guide: {
      from: "The synthetic voice and the band mixed together",
      en: "The synthetic voice and the band together: the song as written.",
      ru: "Синтезированный голос и ансамбль вместе: песня так, как она написана.",
    },
    recording: {
      from: "one of them was chosen",
      en: "A music model performed the song; one of its takes was chosen.",
      ru: "Песню исполнила музыкальная нейросеть; из дублей выбрали один.",
    },
  },
  // Sung in English, and read only on the English page: the Russian page plays the Russian song.
  "umka-jazz-en": {
    idea_and_form: {
      from: "the same tune with new words, a different middle",
      en: "A museum wakes up for its guests with the Umka system: a verse, new words to the same tune, a different middle, the verse again.",
      ru: "A museum wakes up for its guests with the Umka system: a verse, new words to the same tune, a different middle, the verse again.",
    },
    key_and_chords: {
      from: "The verses are in E minor",
      en: "Verses in E minor, the middle in G major.",
      ru: "Verses in E minor, the middle in G major.",
    },
    rhythm_picture: {
      from: "its stressed syllable keeps shifting",
      en: "Swing, with a stressed syllable that keeps moving in the first half of each verse line.",
      ru: "Swing, with a stressed syllable that keeps moving in the first half of each verse line.",
    },
    lyrics: {
      from: "Short phrases, the way people talk",
      en: "Short spoken phrases, fitted to a rhythm that was already decided.",
      ru: "Short spoken phrases, fitted to a rhythm that was already decided.",
    },
    melody: {
      from: "two notes, high then low",
      en: "A tune built from pairs of notes: first a high one, then a low one.",
      ru: "A tune built from pairs of notes: first a high one, then a low one.",
    },
    checks: {
      from: "a computer went through the written song",
      en: "A computer checked the written song syllable by syllable before anyone sang.",
      ru: "A computer checked the written song syllable by syllable before anyone sang.",
    },
    band: {
      from: "a piano and drums",
      en: "A small swing band: piano and drums.",
      ru: "A small swing band: piano and drums.",
    },
    voice: {
      from: "A synthetic singer",
      en: "A synthetic singer: a sketch, not a performance.",
      ru: "A synthetic singer: a sketch, not a performance.",
    },
    sung_guide: {
      from: "The synthetic voice and the band mixed together",
      en: "The synthetic voice and the band together: the song as written.",
      ru: "The synthetic voice and the band together: the song as written.",
    },
    recording: {
      from: "one of them was chosen",
      en: "A music model performed the song; one of its takes was chosen.",
      ru: "A music model performed the song; one of its takes was chosen.",
    },
  },
};

const firstSentence = (text: string) => {
  const plain = text.replaceAll("**", "").trim();
  return /^[\s\S]*?[.!?](?=\s|$)/.exec(plain)?.[0] ?? plain;
};

/** The song's own line if it has one, else the written one, else the first sentence. */
export function stepLine(songId: string, step: Step): Text {
  if (step.summary) return step.summary;
  const written = STEP_LINES[songId]?.[step.id];
  if (written && step.chosen.en.includes(written.from)) return written;
  return { en: firstSentence(step.chosen.en), ru: firstSentence(step.chosen.ru) };
}
