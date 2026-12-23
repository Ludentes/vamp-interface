import { UI } from "../i18n";
import type { Lang, Song } from "../types";

/** Said to an English reader whose song is not in English. A song that names no language is the Russian one. */
export function SungNote({ song, lang }: { song: Pick<Song, "language">; lang: Lang }) {
  if (lang !== "en" || (song.language ?? "ru") !== "ru") return null;
  return <p className="text-muted-foreground">{UI[lang].sungInRussian}</p>;
}
