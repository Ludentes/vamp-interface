import type { Lang, SongRef } from "../types";

/** The songs to try, in order, for a page in this language: the Russian one stands in for a missing English one. */
export function songIds(ref: SongRef, lang: Lang): string[] {
  return typeof ref === "string" ? [ref] : [...new Set([ref[lang], ref.ru])];
}

/** Whether this is one of the song's ids, in either language. */
export const isSong = (ref: SongRef, id: string) => (typeof ref === "string" ? [ref] : [ref.en, ref.ru]).includes(id);
