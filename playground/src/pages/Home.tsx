import { useEffect, useState } from "react";
import { UI } from "../i18n";
import { parseLesson } from "../lesson/parseLesson";
import type { Lang, Lesson } from "../types";

const DEFAULT_SONG = "test-jazz";

async function loadLessons(): Promise<[string, Lesson][]> {
  const read = async (name: string) => {
    const response = await fetch(`lessons/${name}.json`);
    if (!response.ok) throw new Error(`lessons/${name}.json: HTTP ${response.status}`);
    return response.json();
  };
  const ids: string[] = await read("index");
  const lessons = await Promise.allSettled(ids.map(async (id) => [id, parseLesson(await read(id))] as [string, Lesson]));
  return lessons.flatMap((result) => (result.status === "fulfilled" ? [result.value] : []));
}

export function Home({ lang }: { lang: Lang }) {
  const t = UI[lang];
  const [lessons, setLessons] = useState<[string, Lesson][] | null>(null);
  useEffect(() => {
    let stale = false;
    loadLessons()
      .catch((error) => {
        console.error(error);
        return [];
      })
      .then((found) => !stale && setLessons(found));
    return () => {
      stale = true;
    };
  }, []);

  return (
    <>
      <h1 className="font-serif text-3xl leading-tight sm:text-4xl">{t.intro}</h1>
      {lessons === null ? (
        <p role="status">{t.loadingPage}</p>
      ) : lessons.length === 0 ? (
        <p>{t.noLessons}</p>
      ) : (
        <ul className="flex flex-col border-t border-border">
          {lessons.map(([id, lesson]) => (
            <li key={id} className="border-b border-border">
              <a className="block py-5 font-serif text-2xl leading-snug text-primary hover:underline" href={`#/lesson/${id}`}>
                {lesson.question[lang]}
              </a>
            </li>
          ))}
        </ul>
      )}
      {lessons !== null && (
        <p>
          <a className="link" href={`#/song/${lessons[0]?.[1].song ?? DEFAULT_SONG}`}>
            {t.songView}
          </a>
        </p>
      )}
    </>
  );
}
