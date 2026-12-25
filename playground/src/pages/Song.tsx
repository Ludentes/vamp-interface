import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { SoundsWrong } from "../answers/SoundsWrong";
import { UI } from "../i18n";
import { PageTitle } from "./PageTitle";
import { StepAudio } from "./StepAudio";
import { stepLine } from "../content/stepLines";
import { NowChord, useChordNames } from "../score/ChordNames";
import { Deck, PlayerNotices, Volumes, type Version } from "../player/Deck";
import { quartersPerBar } from "../player/engine";
import { useKeys } from "../player/useKeys";
import { usePlayer } from "../player/usePlayer";
import { chordAt, chordsOnPage } from "../score/model";
import { ScoreLegend, ScoreStrip } from "../score/ScoreStrip";
import { loadLessons } from "../lesson/loadLessons";
import { isSong, songIds } from "../lesson/songRef";
import { useSong } from "../song/useSong";
import { SungNote } from "./SungNote";
import type { Lang, Song, SongRef, Step, Text } from "../types";

export function SongView({ id, lang }: { id: string; lang: Lang }) {
  const t = UI[lang];
  const ref = useSongRef(id);
  const { data: whole, id: songId, failed } = useSong(ref ? songIds(ref, lang) : []);
  // A version made for one lesson is heard there: a dozen of them would be a long download and a wall of keys.
  const data = useMemo(() => whole && { ...whole, variants: whole.variants.filter((v) => !v.lesson_only) }, [whole]);
  if (failed) {
    return (
      <p role="alert" className="text-destructive">
        {t.noSong(songId)}
      </p>
    );
  }
  if (!data) return <p role="status">{t.loading}</p>;
  return <SongBody key={songId} song={data} id={songId} lang={lang} />;
}

/** The address names one song; a lesson that uses it says what it is in the other language. */
function useSongRef(id: string): SongRef | null {
  const [found, setFound] = useState<{ id: string; ref: SongRef } | null>(null);
  useEffect(() => {
    let stale = false;
    loadLessons()
      .then(({ lessons }) => lessons.map((l) => l.lesson.song).find((ref) => typeof ref !== "string" && isSong(ref, id)))
      .catch(() => undefined)
      .then((ref) => !stale && setFound({ id, ref: ref ?? id }));
    return () => {
      stale = true;
    };
  }, [id]);
  return found?.id === id ? found.ref : null;
}

/** Scroll within the page without touching the address, which holds the route. */
function jump(anchor: string) {
  const target = document.getElementById(anchor);
  target?.scrollIntoView?.({ block: "start" });
  target?.focus({ preventScroll: true });
}

function SongBody({ song, id, lang }: { song: Song; id: string; lang: Lang }) {
  const t = UI[lang];
  const base = `songs/${id}/`;
  const { engine, state, volume, setVolume } = usePlayer(song, base);
  const perBar = quartersPerBar(song.metre);
  const ids = useMemo(() => song.variants.map((v) => v.id), [song]);
  const versions: Version[] = song.variants.map((v) => ({ id: v.id, label: v.label[lang] }));
  useKeys(engine, ids, perBar);

  const current = song.variants.find((v) => v.id === state.variantId) ?? song.variants[0];
  const others = useMemo(
    () => (current === song.variants[0] ? song.variants.slice(1) : [song.variants[0]]),
    [current, song],
  );
  const chord = chordAt(current, state.positionQ);
  const [names, toggleNames] = useChordNames();
  const compared =
    song.variants.length > 2 ? t.comparedWith(others.map((o) => t.quoted(o.label[lang]))) : undefined;

  // One thing sounds at a time: a step's player stops the others and the whole song.
  const soloStep = (playing: HTMLAudioElement) => {
    engine?.pause();
    for (const audio of document.querySelectorAll("audio")) if (audio !== playing) audio.pause();
  };
  useEffect(() => {
    if (state.status !== "playing") return;
    for (const audio of document.querySelectorAll("audio")) if (!audio.paused) audio.pause();
  }, [state.status]);

  return (
    <>
      <PageTitle tab={`${(song.title ?? { [lang]: t.stepByStep })[lang]} | ${t.title}`}>
        {song.title ? song.title[lang] : t.stepByStep}
      </PageTitle>
      {song.title && <p className="-mt-4 text-muted-foreground">{t.stepByStep}</p>}
      <SungNote song={song} lang={lang} />

      <nav aria-label={t.steps} className="flex flex-wrap gap-x-4 gap-y-1">
        {song.steps.map((step) => (
          <button key={step.id} type="button" className="link py-1" onClick={() => jump(`step-${step.id}`)}>
            {step.title[lang]}
          </button>
        ))}
        <button type="button" className="link py-1" onClick={() => jump("whole-song")}>
          {t.wholeSongTitle}
        </button>
      </nav>

      <ol className="flex flex-col">
        {song.steps.map((step) => (
          <StepSection key={step.id} songId={song.id} step={step} base={base} lang={lang} onPlay={soloStep} />
        ))}
      </ol>

      <section aria-labelledby="whole-song" className="flex flex-col gap-3 border-t-2 border-foreground pt-6">
        <h2 id="whole-song" tabIndex={-1} className="font-serif text-2xl outline-none">
          {t.wholeSongTitle}
        </h2>
        <PlayerNotices state={state} versions={versions} lang={lang} />
        <Deck engine={engine} state={state} song={song} versions={versions} lang={lang} />
        {(state.status === "playing" || state.positionQ > 0) && (
          <SoundsWrong lang={lang} place={() => ({ what: `song/${id}`, version: state.variantId, second: (state.positionQ * 60) / song.bpm })} />
        )}
        <NowChord chord={chord} names={names} toggle={toggleNames} lang={lang} />
        <ScoreStrip song={song} variant={current} others={others} positionQ={state.positionQ} anchorQ={0} names={names} lang={lang} />
        <ScoreLegend variant={current} others={others} onScreen={chordsOnPage(song, current, state.positionQ, 0)} compared={compared} lang={lang} />
        <LoopForm song={song} lang={lang} engine={engine} state={state} />
        <Volumes volume={volume} setVolume={setVolume} lang={lang} />
      </section>
    </>
  );
}

const said = (text: Text, lang: Lang) => text[lang].replaceAll("**", "").trim();

function StepSection({
  songId,
  step,
  base,
  lang,
  onPlay,
}: {
  songId: string;
  step: Step;
  base: string;
  lang: Lang;
  onPlay: (audio: HTMLAudioElement) => void;
}) {
  const t = UI[lang];
  const notes = [
    [t.why, said(step.why, lang)],
    [t.sound, said(step.sound, lang)],
  ].filter(([, text]) => text);
  return (
    <li className="step flex flex-col gap-2 border-t border-border py-5">
      <h2 id={`step-${step.id}`} tabIndex={-1} className="scroll-mt-4 font-serif text-xl outline-none">
        {step.title[lang]}
      </h2>
      <p className="prose-line">{said(stepLine(songId, step), lang)}</p>
      {step.files.map((file) => (
        <StepAudio
          key={file.file}
          src={base + file.file}
          name={step.title[lang]}
          seconds={file.length_s}
          lang={lang}
          onPlay={onPlay}
        />
      ))}
      {/* Last in the step, so that opening it moves nothing above it. */}
      <details>
        <summary className="link w-fit py-1 text-sm">
          {t.reasonsShort}
          <span className="sr-only">: {step.title[lang]}</span>
        </summary>
        <div className="flex flex-col gap-3 pt-2">
          <p className="prose-line">{said(step.chosen, lang)}</p>
          {notes.map(([name, text]) => (
            <div key={name}>
              <h3 className="text-sm font-semibold">{name}</h3>
              <p className="prose-line text-muted-foreground">{text}</p>
            </div>
          ))}
          {step.alternatives.length > 0 && (
            <div>
              <h3 className="text-sm font-semibold">{t.alternatives}</h3>
              <ul className="flex flex-col gap-2 pt-1">
                {step.alternatives.map((alternative, i) => (
                  <li key={i} className="prose-line">
                    <span>{said(alternative.what, lang)}</span>
                    <span className="block text-muted-foreground">{said(alternative.effect, lang)}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </details>
    </li>
  );
}

function LoopForm({
  song,
  lang,
  engine,
  state,
}: {
  song: Song;
  lang: Lang;
  engine: ReturnType<typeof usePlayer>["engine"];
  state: ReturnType<typeof usePlayer>["state"];
}) {
  const t = UI[lang];
  const perBar = quartersPerBar(song.metre);
  const [bars, setBars] = useState({ from: "1", to: String(Math.min(4, song.bars)) });
  const usable = state.status === "ready" || state.status === "playing";
  const [from, to] = [Number(bars.from), Number(bars.to)];
  const valid = Number.isInteger(from) && Number.isInteger(to) && from >= 1 && from <= to && to <= song.bars;
  return (
    <form
      aria-label={t.loop}
      noValidate
      className="flex flex-wrap items-end gap-3"
      onSubmit={(event) => {
        event.preventDefault();
        if (state.loop) engine?.setLoop(null);
        else if (valid) engine?.setLoop([(from - 1) * perBar, to * perBar]);
      }}
    >
      {(["from", "to"] as const).map((end) => (
        <label key={end} className="flex flex-col text-sm">
          {end === "from" ? t.fromBar : t.toBar}
          <input
            type="number"
            min={1}
            max={song.bars}
            value={bars[end]}
            disabled={!usable || state.loop !== null}
            onChange={(event) => setBars({ ...bars, [end]: event.target.value })}
            className="h-10 w-20 rounded-md border border-input bg-card px-2 disabled:opacity-50"
          />
        </label>
      ))}
      <Button type="submit" variant={state.loop ? "default" : "outline"} className="h-10" disabled={!usable || (!state.loop && !valid)}>
        {state.loop ? t.loopOff : t.loopOn}
      </Button>
      {!state.loop && !valid && <p className="w-full text-sm text-destructive">{t.badLoop(song.bars)}</p>}
    </form>
  );
}
