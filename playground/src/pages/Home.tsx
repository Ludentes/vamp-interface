import { useEffect, useState } from "react";
import { UI } from "../i18n";
import { parseLesson } from "../lesson/parseLesson";
import { parseSong } from "../song/parseSong";
import { PageTitle } from "./PageTitle";
import { clock } from "./StepAudio";
import type { Lang, Lesson } from "../types";

const DEFAULT_SONG = "umka-jazz";

interface Found {
  lessons: { id: string; lesson: Lesson; seconds?: number }[];
  /** Ids of the lessons in the index that could not be loaded. */
  lost: string[];
}

async function read(url: string) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

async function loadLessons(): Promise<Found> {
  const ids: string[] = await read("lessons/index.json");
  const results = await Promise.allSettled(
    ids.map(async (id) => {
      const lesson = parseLesson(await read(`lessons/${id}.json`));
      // The length is a nicety: a song that fails here fails properly on the lesson's page.
      const song = await read(`songs/${lesson.song}/song.json`).then(parseSong).catch(() => null);
      // The length of the recording, not of the bars: the players show the file, with its last chord ringing.
      const stems = song?.variants.find((v) => v.id === lesson.variants[0])?.stems;
      return { id, lesson, seconds: stems && Math.max(stems.band.length_s, stems.voice.length_s) };
    }),
  );
  const found: Found = { lessons: [], lost: [] };
  results.forEach((result, i) => {
    if (result.status === "fulfilled") found.lessons.push(result.value);
    else {
      console.error(result.reason);
      found.lost.push(ids[i]);
    }
  });
  return found;
}

export function Home({ lang }: { lang: Lang }) {
  const t = UI[lang];
  const [found, setFound] = useState<Found | null>(null);
  useEffect(() => {
    let stale = false;
    loadLessons()
      .catch((error) => {
        console.error(error);
        return { lessons: [], lost: [] };
      })
      .then((result) => !stale && setFound(result));
    return () => {
      stale = true;
    };
  }, []);

  return (
    <>
      <PageTitle tab={t.title}>{t.intro}</PageTitle>
      {found === null ? (
        <p role="status">{t.loadingPage}</p>
      ) : found.lessons.length === 0 && found.lost.length === 0 ? (
        <p>{t.noLessons}</p>
      ) : (
        <ul className="flex flex-col border-t border-border">
          {found.lessons.map(({ id, lesson, seconds }) => (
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
          ))}
        </ul>
      )}
      {found !== null && found.lost.length > 0 && (
        <p role="alert" className="text-destructive">
          {t.lostLesson(found.lost.join(", "))}
        </p>
      )}
      {found !== null && (
        <p>
          <a className="link" href={`#/song/${found.lessons[0]?.lesson.song ?? DEFAULT_SONG}`}>
            {t.songView}
          </a>
        </p>
      )}
    </>
  );
}
