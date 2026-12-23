import { useEffect, useMemo, useState, type SyntheticEvent } from "react";
import { Button } from "@/components/ui/button";
import { UI } from "../i18n";
import { Deck, PlayerNotices, Volumes, type Version } from "../player/Deck";
import { quartersPerBar } from "../player/engine";
import { useKeys } from "../player/useKeys";
import { usePlayer } from "../player/usePlayer";
import { chordAt } from "../score/model";
import { ScoreStrip } from "../score/ScoreStrip";
import { parseSong } from "../song/parseSong";
import { useJson } from "../song/useJson";
import type { Lang, Song, Step, Text } from "../types";

export function SongView({ id, lang }: { id: string; lang: Lang }) {
  const t = UI[lang];
  const { data, failed } = useJson(`songs/${id}/song.json`, parseSong);
  if (failed) {
    return (
      <p role="alert" className="text-destructive">
        {t.noSong(id)}
      </p>
    );
  }
  if (!data) return <p role="status">{t.loading}</p>;
  return <SongBody key={data.id} song={data} id={id} lang={lang} />;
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
  const versions: Version[] = song.variants.map((v, i) => ({ id: v.id, letter: "ABCDEF"[i], label: v.label[lang] }));
  useKeys(engine, ids, perBar);

  const current = song.variants.find((v) => v.id === state.variantId) ?? song.variants[0];
  const other = current === song.variants[0] ? song.variants[1] : song.variants[0];
  const chord = chordAt(current, state.positionQ);

  // One thing sounds at a time: a step's player stops the others and the whole song.
  const soloStep = (event: SyntheticEvent<HTMLAudioElement>) => {
    engine?.pause();
    for (const audio of document.querySelectorAll("audio")) if (audio !== event.currentTarget) audio.pause();
  };
  useEffect(() => {
    if (state.status !== "playing") return;
    for (const audio of document.querySelectorAll("audio")) if (!audio.paused) audio.pause();
  }, [state.status]);

  return (
    <>
      <h1 className="font-serif text-3xl leading-tight sm:text-4xl">{t.stepByStep}</h1>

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
          <StepSection key={step.id} step={step} base={base} lang={lang} onPlay={soloStep} />
        ))}
      </ol>

      <section aria-labelledby="whole-song" className="flex flex-col gap-3 border-t-2 border-foreground pt-6">
        <h2 id="whole-song" tabIndex={-1} className="font-serif text-2xl outline-none">
          {t.wholeSongTitle}
        </h2>
        <PlayerNotices state={state} versions={versions} lang={lang} />
        <Deck engine={engine} state={state} song={song} versions={versions} lang={lang} />
        <p data-testid="now" className="text-lg">
          {chord && (
            <>
              {t.now}: <strong>{chord.plain[lang]}</strong> · {chord.roman} ({chord.symbol})
            </>
          )}
        </p>
        <ScoreStrip song={song} variant={current} other={other} positionQ={state.positionQ} anchorQ={0} lang={lang} />
        <p className="text-sm text-muted-foreground">{t.legend}</p>
        <LoopForm song={song} lang={lang} engine={engine} state={state} />
        <Volumes volume={volume} setVolume={setVolume} lang={lang} />
      </section>
    </>
  );
}

const said = (text: Text, lang: Lang) => text[lang].replaceAll("**", "").trim();

function StepSection({
  step,
  base,
  lang,
  onPlay,
}: {
  step: Step;
  base: string;
  lang: Lang;
  onPlay: (event: SyntheticEvent<HTMLAudioElement>) => void;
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
      <p className="prose-line">{said(step.chosen, lang)}</p>
      {notes.map(([name, text]) => (
        <div key={name}>
          <h3 className="text-sm font-semibold">{name}</h3>
          <p className="prose-line text-muted-foreground">{text}</p>
        </div>
      ))}
      {step.alternatives.length > 0 && (
        <details>
          <summary className="cursor-pointer py-1 text-sm font-semibold">{t.alternatives}</summary>
          <ul className="flex flex-col gap-2 pt-1">
            {step.alternatives.map((alternative, i) => (
              <li key={i} className="prose-line">
                <span>{said(alternative.what, lang)}</span>
                <span className="block text-muted-foreground">{said(alternative.effect, lang)}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
      {step.files.map((file) => (
        <audio
          key={file.file}
          controls
          preload="metadata"
          src={base + file.file}
          aria-label={t.listenStep(step.title[lang])}
          className="w-full max-w-md"
          onPlay={onPlay}
        />
      ))}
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
