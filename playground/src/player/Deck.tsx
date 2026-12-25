import { Button } from "@/components/ui/button";
import { UI } from "../i18n";
import type { Lang, Part, Song } from "../types";
import { quartersPerBar, type PlayerEngine, type PlayerState } from "./engine";
import { SeekSlider } from "./SeekSlider";

export interface Version {
  id: string;
  /** "A", "B", "C" in a lesson; the song page has none, its versions go by their labels. */
  letter?: string;
  /** What the version is; left out while it would give the lesson away. */
  label?: string;
}

/** The version keys, play, and the position. */
export function Deck({
  engine,
  state,
  song,
  versions,
  place,
  lang,
}: {
  engine: PlayerEngine | null;
  state: PlayerState;
  song: Song;
  versions: Version[];
  /** How to say a position, for a recording that is not counted in bars. */
  place?: (q: number) => string;
  lang: Lang;
}) {
  const t = UI[lang];
  const usable = state.status === "ready" || state.status === "playing";
  const perBar = quartersPerBar(song.metre);
  const barAt = (q: number) => Math.min(Math.floor(q / perBar + 1e-6) + 1, song.bars);
  const say = place ?? ((q: number) => t.bar(barAt(q), song.bars));
  const [from, to] = state.loop ?? [0, song.length_q];

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-3">
        <Button
          className="h-11 min-w-28 rounded-full text-base"
          disabled={!usable}
          onClick={() => (state.status === "playing" ? engine?.pause() : engine?.play())}
        >
          {state.status === "playing" ? t.pause : t.play}
        </Button>
        <span className="text-sm tabular-nums text-muted-foreground">{say(state.positionQ)}</span>
      </div>
      <div role="group" aria-label={t.versions} className={
          versions.length > 3
            ? // Four keys of a phone's width each would break their words: two rows there.
              "grid grid-cols-2 gap-2 sm:auto-cols-fr sm:grid-flow-col sm:grid-cols-none"
            : "grid auto-cols-fr grid-flow-col gap-2"
        }
      >
        {versions.map((v) => (
          <button
            key={v.id}
            type="button"
            data-space-plays
            className="version-key"
            aria-label={v.letter ? [t.version(v.letter), v.label].filter(Boolean).join(": ") : v.label}
            aria-pressed={v.id === state.variantId}
            disabled={!usable || state.failed.includes(v.id)}
            onClick={() => engine?.setVariant(v.id)}
          >
            {v.letter && <span className="font-serif text-2xl leading-none">{v.letter}</span>}
            {v.label && <span
                className={`max-w-full leading-tight sm:text-sm ${versions.length > 2 ? "text-[0.6875rem]" : "text-xs"}`}
              >
                {v.label}
              </span>}
          </button>
        ))}
      </div>
      {/* Room for the thumb, so that it stays inside the sticky player. */}
      <div className="py-1.5">
        <SeekSlider
          label={t.position}
          valueText={say}
          minQ={from}
          maxQ={to}
          stepQ={place ? 1 : perBar}
          positionQ={state.positionQ}
          disabled={!usable}
          onSeek={(q) => engine?.seek(q)}
        />
      </div>
    </div>
  );
}

/** Loading and failure messages. */
export function PlayerNotices({ state, versions, lang }: { state: PlayerState; versions: Version[]; lang: Lang }) {
  const t = UI[lang];
  const broken = versions.filter((v) => state.failed.includes(v.id)).map((v) => v.label ?? v.letter);
  return (
    <>
      {(state.status === "idle" || state.status === "loading") && (
        <p role="status" className="text-muted-foreground">
          {t.loading}
        </p>
      )}
      {(state.status === "error" || broken.length > 0) && (
        <p role="alert" className="text-destructive">
          {state.status === "error" ? t.noAudio : t.broken(broken.join(", "))}
        </p>
      )}
    </>
  );
}

export function Volumes({
  volume,
  setVolume,
  lang,
}: {
  volume: Record<Part, number>;
  setVolume: (part: Part, v: number) => void;
  lang: Lang;
}) {
  const t = UI[lang];
  return (
    <details className="text-sm">
      <summary className="cursor-pointer py-2 text-muted-foreground">{t.volumes}</summary>
      <div className="flex max-w-xs flex-col gap-3 py-2">
        {(["voice", "band"] as const).map((part) => (
          <label key={part} className="flex flex-col gap-1">
            {t[part]}
            <input
              type="range"
              min={0}
              max={100}
              value={Math.round(volume[part] * 100)}
              onChange={(e) => setVolume(part, Number(e.target.value) / 100)}
              className="accent-primary"
            />
          </label>
        ))}
      </div>
    </details>
  );
}
