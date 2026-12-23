import { useState } from "react";
import { UI } from "../i18n";
import type { Chord, Lang } from "../types";

/** Numerals and chord symbols are for those who ask; the choice is remembered. */
export function useChordNames(): [boolean, () => void] {
  const [shown, setShown] = useState(() => localStorage.getItem("chordNames") === "yes");
  const toggle = () => {
    localStorage.setItem("chordNames", shown ? "no" : "yes");
    setShown(!shown);
  };
  return [shown, toggle];
}

export function NowChord({
  chord,
  names,
  toggle,
  lang,
}: {
  chord: Chord | undefined;
  names: boolean;
  toggle: () => void;
  lang: Lang;
}) {
  const t = UI[lang];
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-4">
      <p data-testid="now" className="text-lg">
        {chord && (
          <>
            {t.now}: <strong>{chord.plain[lang]}</strong>
            {names && ` · ${chord.roman} (${chord.symbol})`}
          </>
        )}
      </p>
      <button type="button" data-space-plays className="link py-2 text-sm" aria-pressed={names} onClick={toggle}>
        {t.chordNames}
      </button>
    </div>
  );
}
