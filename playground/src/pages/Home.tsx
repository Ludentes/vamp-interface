import { useEffect, useState } from "react";
import { parseQuestions } from "../choose/session";
import { UI } from "../i18n";
import { loadLessons } from "../lesson/loadLessons";
import { songIds } from "../lesson/songRef";
import { useJson } from "../song/useJson";
import { parseSong } from "../song/parseSong";
import { PageTitle } from "./PageTitle";
import { clock } from "./StepAudio";
import { SungNote } from "./SungNote";
import type { Lang, Lesson, Song } from "../types";

const DEFAULT_SONG = "umka-jazz";

interface Found {
  lang: Lang;
  lessons: { id: string; lesson: Lesson; song?: { id: string; data: Song } }[];
  /** Ids of the lessons in the index that could not be loaded. */
  lost: string[];
}

/** The lessons, each with the song this language's reader will hear. */
async function load(lang: Lang): Promise<Found> {
  const { lessons, lost } = await loadLessons();
  const withSongs = lessons.map(async ({ id, lesson }) => {
    for (const songId of songIds(lesson.song, lang)) {
      // The length and the note are niceties: a song that fails here fails properly on the lesson's page.
      const data = await fetch(`songs/${songId}/song.json`)
        .then((response) => response.json())
        .then(parseSong)
        .catch(() => null);
      if (data) return { id, lesson, song: { id: songId, data } };
    }
    return { id, lesson };
  });
  return { lang, lessons: await Promise.all(withSongs), lost };
}

export function Home({ lang, saves }: { lang: Lang; saves: boolean }) {
  const t = UI[lang];
  // Only where answers are kept, and only if there is something to ask.
  const questions = useJson(saves ? "choose/index.json" : "", parseQuestions);
  const [found, setFound] = useState<Found | null>(null);
  useEffect(() => {
    let stale = false;
    load(lang)
      .catch((error): Found => {
        console.error(error);
        return { lang, lessons: [], lost: [] };
      })
      .then((result) => !stale && setFound(result));
    return () => {
      stale = true;
    };
  }, [lang]);
  // The links and lengths are of one language's songs; the first that is not in English is noted, once.
  const current = found?.lang === lang ? found : null;
  const russian = current?.lessons.find(({ song }) => song && (song.data.language ?? "ru") === "ru")?.song;
  const first = current?.lessons[0];

  return (
    <>
      <PageTitle tab={t.title}>{t.intro}</PageTitle>
      {found === null ? (
        <p role="status">{t.loadingPage}</p>
      ) : found.lessons.length === 0 && found.lost.length === 0 ? (
        <p>{t.noLessons}</p>
      ) : (
        <ul className="flex flex-col border-t border-border">
          {found.lessons.map(({ id, lesson, song }) => {
            // The length of the recording, not of the bars: the players show the file, with its last chord ringing.
            const stems = found.lang === lang ? song?.data.variants.find((v) => v.id === lesson.variants[0])?.stems : undefined;
            const seconds = stems && Math.max(stems.band.length_s, stems.voice?.length_s ?? 0);
            return (
            <li key={id} className="border-b border-border py-5">
              <a className="block text-balance font-serif text-2xl leading-snug text-primary hover:underline" href={`#/lesson/${id}`}>
                {lesson.question[lang]}
              </a>
              <p className="pt-1 text-sm text-muted-foreground">
                {t.lessonFacts(lesson.variants.length)}
                {seconds !== undefined &&
                  ` ${t.songLasts(clock(seconds))}`}
              </p>
            </li>
            );
          })}
        </ul>
      )}
      {russian && <SungNote song={russian.data} lang={lang} />}
      {found !== null && found.lost.length > 0 && (
        <p role="alert" className="text-destructive">
          {t.lostLesson(found.lost.join(", "))}
        </p>
      )}
      {questions.data && (
        <section className="flex flex-col gap-1 border-l-4 border-primary pl-4">
          <a className="font-serif text-2xl text-primary hover:underline" href="#/choose">
            {t.choose}
          </a>
          <p className="text-sm text-muted-foreground">{t.chooseHome}</p>
        </section>
      )}
      {found !== null && (
        <section className="flex flex-col gap-1 border-t border-border pt-5">
          <a className="font-serif text-2xl text-primary hover:underline" href="#/hood">
            {t.hood}
          </a>
          <p className="text-sm text-muted-foreground">{t.hoodHome}</p>
        </section>
      )}
      {current !== null && (
        <p>
          <a className="link" href={`#/song/${first?.song?.id ?? (first ? songIds(first.lesson.song, lang)[0] : DEFAULT_SONG)}`}>
            {t.songView}
          </a>
        </p>
      )}
    </>
  );
}
