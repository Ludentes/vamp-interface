import { memo, useMemo } from "react";
import { UI } from "../i18n";
import { quartersPerBar } from "../player/engine";
import type { Lang, Song, Variant } from "../types";
import { changedChords, changedNotes, chordLevel, PAGE_BARS, pageStart } from "./model";

const HALF_BARS = PAGE_BARS / 2;
/** A syllable this close to the one before it (in quarters) goes on the second line. */
const CROWDED_Q = 1;

interface Props {
  song: Song;
  variant: Variant;
  /** The variant the changes are marked against. */
  other?: Variant;
  positionQ: number;
  /** Where the four-bar pages are lined up: the start of the focus bars. */
  anchorQ: number;
  lang: Lang;
}

/**
 * The page of the score around the playhead: the chords as a road that leaves home and comes back
 * (height = how far), the sung notes, and the syllables. Two halves of two bars each, side by side
 * on a wide screen and one above the other on a phone, so it never scrolls sideways.
 */
export function ScoreStrip({ song, variant, other, positionQ, anchorQ, lang }: Props) {
  const perBar = quartersPerBar(song.metre);
  const halfQ = HALF_BARS * perBar;
  const start = pageStart(Math.min(positionQ, song.length_q - 0.001), perBar, anchorQ);
  return (
    <div className="grid grid-cols-1 gap-y-3 sm:grid-cols-2 sm:gap-y-0">
      {[start, start + halfQ]
        .filter((from) => from < song.length_q)
        .map((from) => (
          <div key={from} className="relative min-w-0">
            <Segment song={song} variant={variant} other={other} from={from} lang={lang} />
            {positionQ >= from && positionQ < from + halfQ && (
              <div
                aria-hidden
                className="pointer-events-none absolute top-6 bottom-0 w-0.5 bg-foreground"
                style={{ left: `${((positionQ - from) / halfQ) * 100}%` }}
              />
            )}
          </div>
        ))}
    </div>
  );
}

/** Two bars. Memoised, so that the moving playhead does not redraw them. */
const Segment = memo(function Segment({
  song,
  variant,
  other,
  from,
  lang,
}: Omit<Props, "positionQ" | "anchorQ"> & { from: number }) {
  const t = UI[lang];
  const perBar = quartersPerBar(song.metre);
  const length = HALF_BARS * perBar;
  const to = from + length;
  const x = (q: number) => `${((q - from) / length) * 100}%`;
  const [low, high] = useMemo(() => {
    const pitches = song.variants.flatMap((v) => v.melody.map((n) => n.pitch));
    return pitches.length ? [Math.min(...pitches), Math.max(...pitches)] : [60, 72];
  }, [song]);

  const chordsChanged = changedChords(variant, other);
  const notesChanged = changedNotes(variant, other);
  const chords = variant.chords
    .map((chord, i) => ({ chord, end: variant.chords[i + 1]?.onset_q ?? song.length_q }))
    .filter(({ chord, end }) => chord.onset_q < to && end > from);
  const notes = variant.melody.filter((n) => n.onset_q < to && n.onset_q + n.dur_q > from);

  const syllables = notes.filter((n) => n.syllable !== "_" && n.onset_q >= from);
  let lastLow = false;
  const rows = syllables.map((n, i) => {
    lastLow = i > 0 && n.onset_q - syllables[i - 1].onset_q < CROWDED_Q && !lastLow;
    return lastLow;
  });

  const bar = from / perBar + 1;
  return (
    <div role="group" aria-label={t.bars(bar, Math.min(bar + HALF_BARS - 1, song.bars))}>
      <div className="flex h-6 text-xs text-muted-foreground">
        {Array.from({ length: HALF_BARS }, (_, i) => (
          <span key={i} className="flex-1 border-l border-border pl-1 tabular-nums">
            {bar + i <= song.bars ? bar + i : ""}
          </span>
        ))}
      </div>

      <div className="relative h-28">
        {chords.map(({ chord, end }) => {
          const left = Math.max(chord.onset_q, from);
          const changed = chordsChanged.has(chord.onset_q);
          const level = chordLevel(chord.function);
          return (
            <div
              key={chord.onset_q}
              data-changed={changed || undefined}
              data-level={level}
              className={`chord chord-${level} absolute flex h-14 flex-col justify-center overflow-hidden px-1.5 leading-tight ${
                changed ? "chord-changed" : ""
              }`}
              style={{ left: x(left), width: `calc(${x(from + Math.min(end, to) - left)} - 2px)`, bottom: `${level * 1.625}rem` }}
            >
              <span className="truncate text-[0.95rem] font-semibold">
                {changed && (
                  <span aria-hidden className="mr-0.5 text-changed">
                    ◆
                  </span>
                )}
                {chord.plain[lang]}
                {changed && <span className="sr-only"> ({t.differs})</span>}
              </span>
              <span className="truncate text-xs opacity-80">{chord.roman}</span>
            </div>
          );
        })}
      </div>

      <div aria-hidden className="relative mt-2 h-20 border-l border-border">
        {notes.map((n) => {
          const left = Math.max(n.onset_q, from);
          return (
            <div
              key={n.onset_q}
              data-changed={notesChanged.has(n.onset_q) || undefined}
              className={`absolute h-1.5 ${notesChanged.has(n.onset_q) ? "note-changed" : "rounded-full bg-foreground"}`}
              style={{
                left: x(left),
                width: `calc(${x(from + Math.min(n.onset_q + n.dur_q, to) - left)} - 2px)`,
                top: `${((high - n.pitch) / Math.max(1, high - low)) * 90}%`,
              }}
            />
          );
        })}
      </div>

      <div className="relative h-11 text-sm">
        {syllables.map((n, i) => (
          <span
            key={n.onset_q}
            className={`absolute whitespace-nowrap ${rows[i] ? "top-5" : "top-0"} ${n.stressed ? "font-semibold" : "text-muted-foreground"}`}
            // A word at the right edge is pulled back inside, so the page never scrolls sideways.
            style={{ left: `min(${x(n.onset_q)}, calc(100% - ${n.syllable.length + 0.5}ch))` }}
          >
            {n.syllable}
          </span>
        ))}
      </div>
    </div>
  );
});
