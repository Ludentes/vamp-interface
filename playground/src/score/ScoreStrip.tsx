import { memo, useMemo } from "react";
import { UI } from "../i18n";
import { quartersPerBar } from "../player/engine";
import type { Chord, Lang, Song, Variant } from "../types";
import { changedChords, chordLevel, movedNotes, PAGE_BARS, pageStart, syllableRows } from "./model";

const HALF_BARS = PAGE_BARS / 2;

interface Props {
  song: Song;
  variant: Variant;
  /** The variants the changes are marked against. */
  others: Variant[];
  positionQ: number;
  /** Where the four-bar pages are lined up: the start of the focus bars. */
  anchorQ: number;
  /** Show numerals under the plain words. */
  names: boolean;
  /** No chord row: for a lesson that is about something else. */
  hideChords?: boolean;
  lang: Lang;
}

/**
 * The page of the score around the playhead: the chords as a road that leaves home and comes back
 * (height = how far), the sung notes, and the syllables. Two halves of two bars each, side by side
 * on a wide screen and one above the other on a phone, so it never scrolls sideways.
 */
export function ScoreStrip({ song, variant, others, positionQ, anchorQ, names, hideChords, lang }: Props) {
  const perBar = quartersPerBar(song.metre);
  const halfQ = HALF_BARS * perBar;
  const start = pageStart(Math.min(positionQ, song.length_q - 0.001), perBar, anchorQ);
  return (
    <div className="grid grid-cols-1 gap-y-3 sm:grid-cols-2 sm:gap-y-0">
      {[start, start + halfQ]
        .filter((from) => from < song.length_q)
        .map((from) => (
          <div key={from} className="relative min-w-0">
            <Segment song={song} variant={variant} others={others} from={from} names={names} hideChords={hideChords} lang={lang} />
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
  others,
  from,
  names,
  hideChords,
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

  const chordsChanged = changedChords(variant, others);
  const moved = movedNotes(variant, others);
  const chords = variant.chords
    .map((chord, i) => ({ chord, end: variant.chords[i + 1]?.onset_q ?? song.length_q }))
    .filter(({ chord, end }) => chord.onset_q < to && end > from);
  const notes = variant.melody
    .map((n, i) => ({ ...n, index: i }))
    .filter((n) => n.onset_q < to && n.onset_q + n.dur_q > from);
  // Several compared versions may have the note in the same place: one outline for each place.
  const places = new Map([...moved.values()].flat().map((n) => [`${n.onset_q}:${n.pitch}`, n]));
  const ghosts = [...places].filter(([, n]) => n.onset_q >= from && n.onset_q < to);

  // A syllable held over several notes is marked when any of them moved.
  const movedSyllables = new Set<number>();
  let syllableIndex = -1;
  variant.melody.forEach((n, i) => {
    if (n.syllable !== "_") syllableIndex = i;
    if (moved.has(i)) movedSyllables.add(syllableIndex);
  });

  const syllables = syllableRows(
    notes.filter((n) => n.syllable !== "_" && n.onset_q >= from),
    from,
    length,
  );

  const beatQ = 4 / Number(song.metre.split("/")[1]);
  const beats = Array.from({ length: Math.round(length / beatQ) }, (_, i) => from + i * beatQ);
  const top = (pitch: number) => `${((high - pitch) / Math.max(1, high - low)) * 82}%`;
  const width = (start: number, end: number) => `calc(${x(from + Math.min(end, to) - start)} - 2px)`;

  const bar = from / perBar + 1;
  return (
    <div role="group" aria-label={t.bars(bar, Math.min(bar + HALF_BARS - 1, song.bars))}>
      <div className="flex h-6 text-xs text-muted-foreground">
        {Array.from({ length: HALF_BARS }, (_, i) => (
          <span key={i} className="flex-1 pl-1 tabular-nums">
            {bar + i <= song.bars ? bar + i : ""}
          </span>
        ))}
      </div>

      <div className="relative">
        {/* The grid: every beat, and the bar lines stronger. */}
        <div aria-hidden className="absolute inset-0">
          {beats.map((q) => (
            <div
              key={q}
              data-beat={q % perBar === 0 ? "bar" : "beat"}
              className={`absolute inset-y-0 ${q % perBar === 0 ? "w-0.5 bg-input" : "w-px bg-border"}`}
              style={{ left: x(q) }}
            />
          ))}
        </div>

        {!hideChords && (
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
                  className={`chord chord-${level} absolute flex h-14 flex-col justify-center overflow-hidden px-1 leading-tight ${
                    changed ? "chord-changed" : ""
                  }`}
                  style={{ left: x(left), width: width(left, end), bottom: `${level * 1.625}rem` }}
                >
                  {/* In the corner: in the line it took the room of the word's last letter. */}
                  {changed && (
                    <span aria-hidden className="absolute top-0.5 right-1 z-[1] text-[0.625rem] leading-none text-changed">
                      ◆
                    </span>
                  )}
                  <span data-label className="relative z-[1] line-clamp-2 text-[0.8rem] font-semibold">
                    {chord.plain[lang]}
                    {changed && <span className="sr-only"> ({t.differs})</span>}
                  </span>
                  {names && <span className="relative z-[1] truncate text-xs opacity-80">{chord.symbol}</span>}
                </div>
              );
            })}
          </div>
        )}

        <div aria-hidden className="relative mt-2 h-24">
          {ghosts.map(([place, n]) => (
            <div
              key={place}
              data-ghost
              className="note-ghost"
              style={{ left: x(n.onset_q), width: width(n.onset_q, n.onset_q + n.dur_q), top: top(n.pitch) }}
            />
          ))}
          {notes.map((n) => {
            const left = Math.max(n.onset_q, from);
            return (
              <div
                key={n.index}
                data-note
                data-changed={moved.has(n.index) || undefined}
                className={`note ${moved.has(n.index) ? "note-moved" : ""} ${n.onset_q < from ? "note-tail" : ""}`}
                style={{ left: x(left), width: width(left, n.onset_q + n.dur_q), top: top(n.pitch) }}
              />
            );
          })}
        </div>
      </div>

      <div data-syllables className="relative h-[3.75rem] text-sm leading-5">
        {syllables.map((n) => (
          <span
            key={n.index}
            className={`absolute whitespace-nowrap ${n.stressed ? "font-semibold" : "text-muted-foreground"} ${
              movedSyllables.has(n.index) ? "text-changed" : ""
            }`}
            style={{ left: x(n.at), top: `${n.row * 1.25}rem` }}
          >
            {n.syllable}
            {movedSyllables.has(n.index) && <span className="sr-only"> ({t.differs})</span>}
          </span>
        ))}
      </div>
    </div>
  );
});

/** What the marks of the score mean; only what is there to be seen. */
export function ScoreLegend({
  variant,
  others,
  onScreen,
  compared,
  hideChords,
  lang,
}: {
  variant: Variant;
  others: Variant[];
  /** The chords of the page that is shown. */
  onScreen: Chord[];
  /** With more than two versions: which ones the marks compare with. */
  compared?: string;
  hideChords?: boolean;
  lang: Lang;
}) {
  const t = UI[lang];
  const chordsMarked = !hideChords && changedChords(variant, others).size > 0;
  const notesMarked = movedNotes(variant, others).size > 0;
  return (
    <div className="flex flex-col gap-1 text-sm text-muted-foreground">
      {!hideChords && <p>{t.legendTension}</p>}
      {!hideChords && onScreen.some((c) => c.plain.en === "colour") && <p>{t.legendColour}</p>}
      {!hideChords && onScreen.some((c) => c.plain.en === "stop") && <p>{t.legendStop}</p>}
      {!hideChords && onScreen.some((c) => c.plain.en === "pull") && <p>{t.legendPull}</p>}
      {!hideChords && onScreen.some((c) => c.plain.en === "pull elsewhere") && <p>{t.legendElsewhere}</p>}
      <p>{t.legendBeats}</p>
      {chordsMarked && <p>{t.legendChords}</p>}
      {notesMarked && <p>{t.legendNotes}</p>}
      {compared && (chordsMarked || notesMarked) && <p>{compared}</p>}
    </div>
  );
}
