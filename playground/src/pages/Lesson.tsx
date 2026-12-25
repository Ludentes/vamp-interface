import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { outbox } from "../answers";
import { SoundsWrong } from "../answers/SoundsWrong";
import { UI } from "../i18n";
import { PageTitle } from "./PageTitle";
import { NowChord, useChordNames } from "../score/ChordNames";
import { parseLesson } from "../lesson/parseLesson";
import { Deck, PlayerNotices, Volumes, type Version } from "../player/Deck";
import { quartersPerBar } from "../player/engine";
import { useKeys } from "../player/useKeys";
import { usePlayer } from "../player/usePlayer";
import { chordAt, chordsOnPage } from "../score/model";
import { ScoreLegend, ScoreStrip } from "../score/ScoreStrip";
import { songIds } from "../lesson/songRef";
import { useJson } from "../song/useJson";
import { useSong } from "../song/useSong";
import { SungNote } from "./SungNote";
import type { Lang, Lesson as LessonData, Song, Text } from "../types";

export function Lesson({ id, lang }: { id: string; lang: Lang }) {
  const t = UI[lang];
  const lesson = useJson(`lessons/${id}.json`, parseLesson);
  const song = useSong(lesson.data ? songIds(lesson.data.song, lang) : []);

  if (lesson.failed || song.failed) {
    return (
      <p role="alert" className="text-destructive">
        {lesson.failed ? t.noLesson(id) : t.noSong(song.id)}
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
  // Another song is another lesson body: nothing is carried over.
  return <LessonBody key={`${id}/${song.id}`} id={id} songId={song.id} lesson={lesson.data} song={song.data} lang={lang} />;
}

function LessonBody({
  id,
  lesson,
  song,
  songId,
  lang,
}: {
  id: string;
  lesson: LessonData;
  song: Song;
  songId: string;
  lang: Lang;
}) {
  const t = UI[lang];
  // Only the lesson's versions, in its order: A first, and nothing else is downloaded.
  const own = useMemo(
    () => ({ ...song, variants: lesson.variants.map((id) => song.variants.find((v) => v.id === id)!) }),
    [lesson, song],
  );
  const variants = own.variants;
  const { engine, state, volume, setVolume } = usePlayer(own, `songs/${songId}/`);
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
    label: revealed ? (lesson.labels?.[i] ?? v.label)[lang] : undefined,
  }));
  useKeys(engine, lesson.variants, perBar);

  // Start on the focus bars.
  useEffect(() => {
    engine?.setLoop([focusFrom, focusTo]);
  }, [engine, focusFrom, focusTo]);
  useEffect(() => {
    if (revealed) explanationRef.current?.focus({ preventScroll: true });
  }, [revealed]);

  /** Saved as the English words of the choice: a reworded choice is then a new answer, not the old one's. */
  const give = (i: number) => {
    setAnswer(i);
    void outbox.record(lang, "lesson", id, i < 0 ? "skipped" : lesson.choices[i].en, { song: songId });
  };

  const playFromTop = () => {
    setWhole(true);
    engine?.playFromStart();
  };
  const backToFocus = () => {
    setWhole(false);
    engine?.setLoop([focusFrom, focusTo]);
  };

  const current = variants.find((v) => v.id === state.variantId) ?? variants[0];
  // A is compared with every other version; B and C with A.
  const others = useMemo(
    () => (current === variants[0] ? variants.slice(1) : [variants[0]]),
    [current, variants],
  );
  const chord = chordAt(current, state.positionQ);
  // Only what this version did differently; with the chords left out, a clash with one says nothing.
  const rubs = lesson.hide_chords ? [] : current.checks.filter((c) => c.new);
  const [names, toggleNames] = useChordNames();
  const compared =
    variants.length > 2
      ? t.comparedWith(others.map((o) => "ABC"[variants.indexOf(o)]))
      : undefined;
  const usable = state.status === "ready" || state.status === "playing";

  return (
    <>
      <PageTitle tab={`${lesson.title[lang]} | ${t.title}`}>{lesson.question[lang]}</PageTitle>

      {/* Siblings of the rest of the page, so that the keys stay stuck for the whole of it. */}
      <div className="flex flex-col gap-3">
        {lesson.listen_for && <p className="prose-line text-lg">{lesson.listen_for[lang]}</p>}
        <p className="text-muted-foreground">{t.listen}</p>
        <SungNote song={song} lang={lang} />
        <PlayerNotices state={state} versions={versions} lang={lang} />
      </div>
      <section aria-label={t.player} className="deck -my-5">
        <Deck engine={engine} state={state} song={song} versions={versions} lang={lang} />
      </section>
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground">
          {!whole && <span>{t.looping(firstBar, lastBar)}</span>}
          <button type="button" data-space-plays className="link py-1" onClick={whole ? backToFocus : playFromTop}>
            {whole ? t.backToFocus(firstBar, lastBar) : t.wholeSong}
          </button>
        </div>
        {(state.status === "playing" || state.positionQ > focusFrom) && (
          <SoundsWrong lang={lang} place={() => ({ what: `song/${songId}`, version: state.variantId, second: (state.positionQ * 60) / song.bpm })} />
        )}
        {variants.every((v) => v.stems.voice) && <Volumes volume={volume} setVolume={setVolume} lang={lang} />}
        <p className="hidden text-xs text-muted-foreground sm:block">{t.keys}</p>
      </div>

      <section className="flex flex-col gap-3 border-t border-border pt-6">
        <h2 id="listening-question" className="font-serif text-xl">
          {lesson.listening_question[lang]}
        </h2>
        {/* A list of statements, so that an answer is not mistaken for a version key. */}
        <div id="answers" role="group" aria-labelledby="listening-question" className="flex flex-col">
          {lesson.choices.map((choice, i) => (
            <button key={i} type="button" className="answer" aria-pressed={answer === i} onClick={() => give(i)}>
              {choice[lang]}
            </button>
          ))}
          {!revealed && (
            <button type="button" className="link self-start py-3 text-sm" onClick={() => give(-1)}>
              {t.skip}
            </button>
          )}
        </div>
      </section>

      {revealed && (
        <>
          <section className="flex flex-col gap-4 motion-safe:animate-in motion-safe:fade-in motion-safe:duration-500">
            <h2 ref={explanationRef} tabIndex={-1} className="font-serif text-2xl outline-none">
              {t.whatChanged}
            </h2>
            {answer >= 0 && (
              <>
                <p className="text-muted-foreground">{t.youAnswered(lesson.choices[answer][lang])}</p>
                {lesson.choices[answer].reply && <p className="prose-line">{lesson.choices[answer].reply[lang]}</p>}
              </>
            )}
            <ul aria-label={t.which}>
              {versions.map((v) => (
                <li key={v.id}>
                  <strong>{v.letter}</strong>: {v.label}
                </li>
              ))}
            </ul>
            <div className="flex flex-col gap-2">
              {!lesson.hide_chords && <NowChord chord={chord} names={names} toggle={toggleNames} lang={lang} />}
              <ScoreStrip
                song={song}
                variant={current}
                others={others}
                positionQ={state.positionQ}
                anchorQ={focusFrom}
                names={names}
                hideChords={lesson.hide_chords}
                lang={lang}
              />
              <ScoreLegend
                variant={current}
                others={others}
                onScreen={chordsOnPage(song, current, state.positionQ, focusFrom)}
                compared={compared}
                hideChords={lesson.hide_chords}
                lang={lang}
              />
            </div>

            <Explanation blocks={lesson.explanation} lang={lang} />

            {rubs.length > 0 && (
              <details className="text-sm" open>
                <summary className="cursor-pointer py-1">{t.rubs}</summary>
                <ul className="list-disc pl-5">
                  {rubs.map((check, i) => (
                    <li key={i}>
                      {check[lang]}
                      <span className="text-changed"> ◆ {t.newRub}</span>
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
            <p id="change-question">{lesson.change_question[lang]}</p>
            <div role="group" aria-labelledby="change-question" className="flex flex-wrap gap-2">
              {variants.map((v, i) => (
                <Button
                  key={v.id}
                  variant={state.variantId === v.id ? "default" : "outline"}
                  aria-pressed={state.variantId === v.id}
                  data-space-plays
                  className="h-auto min-h-11 max-w-full px-4 py-2 whitespace-normal"
                  disabled={!usable || state.failed.includes(v.id)}
                  onClick={() => {
                    engine?.setVariant(v.id);
                    playFromTop();
                  }}
                >
                  {versions[i].label}
                </Button>
              ))}
            </div>
          </section>

          {lesson.check && (
            <section className="flex flex-col items-start gap-3 border-t border-border pt-6">
              <h2 className="font-serif text-xl">{t.tryEar}</h2>
              <p className="prose-line">{lesson.check[lang]}</p>
              <Button
                data-space-plays
                className="h-auto min-h-11 rounded-full px-5 py-2 whitespace-normal"
                disabled={!usable}
                onClick={() => {
                  // The question speaks of the first version, whichever is on.
                  engine?.setVariant(variants[0].id);
                  playFromTop();
                }}
              >
                {t.playFromStart}
              </Button>
              {lesson.check_answer && <CheckAnswer answer={lesson.check_answer} lang={lang} />}
            </section>
          )}

          {song.steps.length > 0 && (
            <p>
              <a className="link" href={`#/song/${songId}`}>
                {t.songView}
              </a>
            </p>
          )}
        </>
      )}
    </>
  );
}

/** How many paragraphs a narrow screen shows before it asks. */
const SHOWN = 3;

function Explanation({ blocks, lang }: { blocks: LessonData["explanation"]; lang: Lang }) {
  const [more, setMore] = useState(false);
  const first = useRef<HTMLParagraphElement>(null);
  // The button goes once pressed; reading carries on from the first paragraph it opened.
  useEffect(() => {
    if (more) first.current?.focus({ preventScroll: true });
  }, [more]);
  const paragraph = (block: LessonData["explanation"][number], i: number) => (
    <p key={i} ref={i === SHOWN ? first : undefined} tabIndex={i === SHOWN ? -1 : undefined} className="prose-line">
      {block.text[lang]}
    </p>
  );
  return (
    <div data-explanation className="flex flex-col gap-4">
      {blocks.slice(0, SHOWN).map(paragraph)}
      {blocks.length > SHOWN && (
        <>
          {!more && (
            <button
              type="button"
              className="link self-start py-2 sm:hidden"
              aria-expanded={false}
              aria-controls="more-explanation"
              onClick={() => setMore(true)}
            >
              {UI[lang].readMore}
            </button>
          )}
          <div id="more-explanation" className={more ? "flex flex-col gap-4" : "flex flex-col gap-4 max-sm:hidden"}>
            {blocks.slice(SHOWN).map((block, i) => paragraph(block, i + SHOWN))}
          </div>
        </>
      )}
    </div>
  );
}

/** The answer to "Try your ear": below its button, and announced when it appears. */
function CheckAnswer({ answer, lang }: { answer: Text; lang: Lang }) {
  const [shown, setShown] = useState(false);
  return (
    <div className="flex flex-col items-start">
      <button type="button" className="link py-2" aria-expanded={shown} onClick={() => setShown(!shown)}>
        {shown ? UI[lang].hideAnswer : UI[lang].showAnswer}
      </button>
      {/* Present before it is filled, so that screen readers announce it. */}
      <p role="status" className="prose-line">
        {shown && answer[lang]}
      </p>
    </div>
  );
}
