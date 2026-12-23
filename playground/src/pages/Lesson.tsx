import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { UI } from "../i18n";
import { parseLesson } from "../lesson/parseLesson";
import { Deck, PlayerNotices, Volumes, type Version } from "../player/Deck";
import { quartersPerBar } from "../player/engine";
import { useKeys } from "../player/useKeys";
import { usePlayer } from "../player/usePlayer";
import { chordAt } from "../score/model";
import { ScoreStrip } from "../score/ScoreStrip";
import { parseSong } from "../song/parseSong";
import { useJson } from "../song/useJson";
import type { Lang, Lesson as LessonData, Song } from "../types";

export function Lesson({ id, lang }: { id: string; lang: Lang }) {
  const t = UI[lang];
  const lesson = useJson(`lessons/${id}.json`, parseLesson);
  const songId = lesson.data?.song;
  const song = useJson(songId ? `songs/${songId}/song.json` : "", parseSong);

  if (lesson.failed || song.failed) {
    return (
      <p role="alert" className="text-destructive">
        {lesson.failed ? t.noLesson(id) : t.noSong(songId!)}
      </p>
    );
  }
  if (!lesson.data || !song.data) return <p role="status">{t.loading}</p>;
  if (!lesson.data.variants.every((v) => song.data!.variants.some((s) => s.id === v))) {
    return (
      <p role="alert" className="text-destructive">
        {t.noLesson(id)}
      </p>
    );
  }
  return <LessonBody key={id} lesson={lesson.data} song={song.data} lang={lang} />;
}

function LessonBody({ lesson, song, lang }: { lesson: LessonData; song: Song; lang: Lang }) {
  const t = UI[lang];
  // Only the lesson's versions, in its order: A first, and nothing else is downloaded.
  const own = useMemo(
    () => ({ ...song, variants: lesson.variants.map((id) => song.variants.find((v) => v.id === id)!) }),
    [lesson, song],
  );
  const variants = own.variants;
  const { engine, state, volume, setVolume } = usePlayer(own, `songs/${song.id}/`);
  /** null: not answered yet; -1: skipped. */
  const [answer, setAnswer] = useState<number | null>(null);
  const [whole, setWhole] = useState(false);
  const revealed = answer !== null;
  const explanationRef = useRef<HTMLHeadingElement>(null);

  const perBar = quartersPerBar(song.metre);
  const [firstBar, lastBar] = lesson.focus_bars;
  const focusFrom = (firstBar - 1) * perBar;
  const focusTo = lastBar * perBar;

  const versions: Version[] = variants.map((v, i) => ({
    id: v.id,
    letter: "ABC"[i],
    label: revealed ? v.label[lang] : undefined,
  }));
  useKeys(engine, lesson.variants, perBar);

  // Start on the focus bars.
  useEffect(() => {
    engine?.setLoop([focusFrom, focusTo]);
  }, [engine, focusFrom, focusTo]);
  useEffect(() => {
    if (revealed) explanationRef.current?.focus({ preventScroll: true });
  }, [revealed]);

  const playWhole = (yes: boolean) => {
    setWhole(yes);
    engine?.setLoop(yes ? null : [focusFrom, focusTo]);
  };

  const current = variants.find((v) => v.id === state.variantId) ?? variants[0];
  const other = current === variants[0] ? variants[1] : variants[0];
  const chord = chordAt(current, state.positionQ);

  return (
    <>
      <h1 className="font-serif text-3xl leading-tight sm:text-4xl">{lesson.question[lang]}</h1>

      {/* Siblings of the rest of the page, so that the keys stay stuck for the whole of it. */}
      <div className="flex flex-col gap-3">
        <p className="text-muted-foreground">{t.listen}</p>
        <PlayerNotices state={state} versions={versions} lang={lang} />
      </div>
      <section aria-label={t.player} className="deck -my-5">
        <Deck engine={engine} state={state} song={song} versions={versions} lang={lang} />
      </section>
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground">
          {!whole && <span>{t.looping(firstBar, lastBar)}</span>}
          <button type="button" className="link py-1" onClick={() => playWhole(!whole)}>
            {whole ? t.backToFocus(firstBar, lastBar) : t.wholeSong}
          </button>
        </div>
        <Volumes volume={volume} setVolume={setVolume} lang={lang} />
        <p className="hidden text-xs text-muted-foreground sm:block">{t.keys}</p>
      </div>

      <section className="flex flex-col gap-3 border-t border-border pt-6">
        <h2 id="listening-question" className="font-serif text-xl">
          {lesson.listening_question[lang]}
        </h2>
        <div id="answers" role="group" aria-labelledby="listening-question" className="flex flex-wrap gap-2">
          {lesson.choices.map((choice, i) => (
            <Button
              key={i}
              variant={answer === i ? "default" : "outline"}
              aria-pressed={answer === i}
              className="h-auto min-h-11 min-w-16 px-5 py-2 whitespace-normal"
              onClick={() => setAnswer(i)}
            >
              {choice[lang]}
            </Button>
          ))}
          {!revealed && (
            <Button variant="link" className="h-auto min-h-11 px-2 whitespace-normal" onClick={() => setAnswer(-1)}>
              {t.skip}
            </Button>
          )}
        </div>
      </section>

      {revealed && (
        <>
          <section className="flex flex-col gap-4 motion-safe:animate-in motion-safe:fade-in motion-safe:duration-500">
            <h2 ref={explanationRef} tabIndex={-1} className="font-serif text-2xl outline-none">
              {t.whatChanged}
            </h2>
            {answer >= 0 && <p className="text-muted-foreground">{t.youAnswered(lesson.choices[answer][lang])}</p>}
            {lesson.explanation.map((block, i) => (
              <p key={i} className="prose-line">
                {block.text[lang]}
              </p>
            ))}

            <div className="flex flex-col gap-2">
              <p data-testid="now" className="text-lg">
                {chord && (
                  <>
                    {t.now}: <strong>{chord.plain[lang]}</strong> · {chord.roman} ({chord.symbol})
                  </>
                )}
              </p>
              <ScoreStrip
                song={song}
                variant={current}
                other={other}
                positionQ={state.positionQ}
                anchorQ={focusFrom}
                lang={lang}
              />
              <p className="text-sm text-muted-foreground">{t.legend}</p>
            </div>

            {current.checks.length > 0 && (
              <details className="text-sm" open={current.checks.some((c) => c.new)}>
                <summary className="cursor-pointer py-1">{t.rubs}</summary>
                <ul className="list-disc pl-5">
                  {current.checks.map((check, i) => (
                    <li key={i}>
                      {check[lang]}
                      {check.new && <span className="text-changed"> ◆ {t.newRub}</span>}
                    </li>
                  ))}
                </ul>
              </details>
            )}

            {lesson.term && (
              <dl className="border-l-4 border-primary pl-4">
                <dt className="font-serif text-xl">{lesson.term.name[lang]}</dt>
                <dd className="prose-line">{lesson.term.meaning[lang]}</dd>
              </dl>
            )}
          </section>

          <section className="flex flex-col gap-2 border-t border-border pt-6">
            <h2 className="font-serif text-xl">{t.changeIt}</h2>
            <fieldset className="flex flex-col">
              <legend className="pb-1">{lesson.change_question[lang]}</legend>
              {variants.map((v) => (
                <label key={v.id} className="flex min-h-11 items-center gap-3">
                  <input
                    type="radio"
                    name="change"
                    className="size-5 accent-primary"
                    checked={state.variantId === v.id}
                    disabled={state.failed.includes(v.id)}
                    onChange={() => {
                      engine?.setVariant(v.id);
                      playWhole(true);
                    }}
                  />
                  {v.label[lang]}
                </label>
              ))}
            </fieldset>
          </section>

          <p>
            <a className="link" href={`#/song/${song.id}`}>
              {t.songView}
            </a>
          </p>
        </>
      )}
    </>
  );
}
