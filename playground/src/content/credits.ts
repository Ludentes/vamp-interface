import type { Text } from "../types";

export interface Credit {
  /** What it is on this site. */
  what: Text;
  /** The credit line itself, as its owner asks for it. */
  by: string;
  licence?: Text;
  links: { name: string; url: string }[];
}

export const CREDITS: Credit[] = [
  {
    what: { en: "The voice in the lessons and in the demo", ru: "Голос в уроках и в демозаписи" },
    by: "Vocal: CHiAKi (DiffSinger)",
    links: [{ name: "chiaki.ch", url: "https://chiaki.ch" }],
  },
  {
    what: {
      en: "The voice that the finished recordings were guided by",
      ru: "Голос, по которому сделаны готовые записи",
    },
    by: "Guide Vocal: CHiAKi (DiffSinger)",
    links: [{ name: "chiaki.ch", url: "https://chiaki.ch" }],
  },
  {
    what: { en: "The singing and playing in the finished recordings", ru: "Пение и игра в готовых записях" },
    by: "ACE-Step 1.5",
    licence: { en: "MIT licence", ru: "лицензия MIT" },
    links: [{ name: "github.com/ace-step/ACE-Step-1.5", url: "https://github.com/ace-step/ACE-Step-1.5" }],
  },
  {
    what: {
      en: "The piano, played by our program from the written notes, then mixed",
      ru: "Фортепиано: наша программа проигрывает ноты, затем мы сводим звук",
    },
    by: "Salamander Grand Piano V3, Alexander Holm",
    licence: { en: "Creative Commons Attribution 3.0", ru: "Creative Commons Attribution 3.0" },
    links: [
      { name: "archive.org", url: "https://archive.org/details/SalamanderGrandPianoV3" },
      { name: "CC BY 3.0", url: "https://creativecommons.org/licenses/by/3.0/" },
    ],
  },
  {
    what: { en: "The fonts", ru: "Шрифты" },
    by: "Golos Text, Literata",
    licence: { en: "SIL Open Font License 1.1", ru: "SIL Open Font License 1.1" },
    links: [{ name: "openfontlicense.org", url: "https://openfontlicense.org" }],
  },
];
