import { useEffect, useRef, useState } from "react";
import { UI } from "../i18n";
import type { Lang } from "../types";
import { outbox, useSaves } from "./index";

/** What a listener can say is wrong, in the order shown. */
const FAULTS = ["trembles", "word", "note", "noise", "other"] as const;

export interface Place {
  /** What is playing: a song, one step's recording, or an excerpt. */
  what: string;
  version?: string;
  second: number;
}

/** Marks a place in a recording: one tap keeps the second, a second tap says what was wrong there. */
export function SoundsWrong({ place, lang }: { place: () => Place; lang: Lang }) {
  const t = UI[lang];
  const saves = useSaves();
  const [marked, setMarked] = useState<Place | null>(null);
  const [thanked, setThanked] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const first = useRef<HTMLButtonElement>(null);
  const used = useRef(false);
  // The keys come and go under the reader's hands: the focus goes with them.
  useEffect(() => {
    if (marked) first.current?.focus({ preventScroll: true });
    else if (used.current) button.current?.focus({ preventScroll: true });
  }, [marked]);
  useEffect(() => {
    if (!thanked) return;
    const timer = setTimeout(() => setThanked(false), 4000);
    return () => clearTimeout(timer);
  }, [thanked]);
  if (!saves) return null;

  const close = () => {
    used.current = true;
    setMarked(null);
  };
  return (
    <div className="flex flex-col items-start text-sm" onKeyDown={(event) => marked && event.key === "Escape" && close()}>
      {marked ? (
        <div role="group" aria-label={t.whatIsWrong} className="flex flex-wrap items-center gap-2">
          <span>{t.whatIsWrong}</span>
          {FAULTS.map((fault, i) => (
            <button
              key={fault}
              ref={i === 0 ? first : undefined}
              type="button"
              className="min-h-11 rounded-full border border-input bg-card px-4 hover:bg-secondary"
              onClick={() => {
                const { what, version, second } = marked;
                void outbox.record(lang, "fault", what, fault, { version, second: Math.round(second * 10) / 10 });
                setThanked(true);
                close();
              }}
            >
              {t.faults[fault]}
            </button>
          ))}
          <button type="button" className="link min-h-11 px-2" onClick={close}>
            {t.cancel}
          </button>
        </div>
      ) : (
        <button
          ref={button}
          type="button"
          className="link py-2"
          onClick={() => {
            setThanked(false);
            setMarked(place());
          }}
        >
          {t.soundsWrong}
        </button>
      )}
      <p role="status">{thanked && t.placeNoted}</p>
    </div>
  );
}
