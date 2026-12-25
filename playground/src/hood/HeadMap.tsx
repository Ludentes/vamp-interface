import { useRef, useState, type KeyboardEvent } from "react";
import { UI } from "../i18n";
import type { Lang } from "../types";
import { percent, type HeadId, type Heads, type Token } from "./hood";

const same = (a: HeadId, b: HeadId) => a[0] === b[0] && a[1] === b[1];

/** Every attention head as a square, and what the chosen one looks at. Gets plain numbers, knows no files. */
export function HeadMap({ heads, off, lang }: { heads: Heads; off: HeadId[]; lang: Lang }) {
  const t = UI[lang];
  const { share, per_layer: width, layers } = heads;
  const max = Math.max(...share.flat());
  const darkest: HeadId = [0, 0];
  share.forEach((row, l) => row.forEach((v, h) => v > share[darkest[0]][darkest[1]] && darkest.splice(0, 2, l, h)));
  const [chosen, setChosen] = useState<HeadId>(darkest);
  const grid = useRef<HTMLDivElement>(null);

  const name = (id: HeadId) =>
    [`${t.head(...id)}: ${t.headShare(percent(share[id[0]][id[1]], lang))}`, off.some((o) => same(o, id)) && t.headOff]
      .filter(Boolean)
      .join(", ");

  // One tab stop for the whole map; the arrows walk in it.
  const onKeyDown = (event: KeyboardEvent) => {
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
    if (!step || event.altKey || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    const layer = Math.min(Math.max(chosen[0] + step[0], 0), layers - 1);
    const head = Math.min(Math.max(chosen[1] + step[1], 0), width - 1);
    setChosen([layer, head]);
    grid.current?.querySelectorAll<HTMLButtonElement>("button")[layer * width + head]?.focus();
  };

  return (
    <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:gap-6">
      <div className="flex w-full max-w-sm flex-none flex-col gap-2 sm:w-80">
        <div ref={grid} role="group" aria-label={t.theMap} className="head-map" onKeyDown={onKeyDown}>
          {share.flatMap((row, layer) =>
            row.map((value, head) => {
              const id: HeadId = [layer, head];
              const isOff = off.some((o) => same(o, id));
              return (
                <button
                  key={`${layer}.${head}`}
                  type="button"
                  tabIndex={same(chosen, id) ? 0 : -1}
                  aria-label={name(id)}
                  aria-pressed={same(chosen, id)}
                  data-off={isOff || undefined}
                  style={{
                    background: `color-mix(in srgb, var(--primary) ${Math.round((value / max) * 100)}%, var(--card))`,
                  }}
                  onClick={() => setChosen(id)}
                >
                  {isOff && (
                    <span aria-hidden="true" className="head-cross">
                      ×
                    </span>
                  )}
                </button>
              );
            }),
          )}
        </div>
        <p className="text-xs text-muted-foreground">
          {t.mapLegend(percent(max, lang))} <span className="max-sm:hidden">{t.mapKeys}</span>
        </p>
      </div>
      <HeadLook heads={heads} id={chosen} onChoose={setChosen} lang={lang} />
    </div>
  );
}

export function tokenName({ kind, text, word, again }: Token, lang: Lang): string {
  const t = UI[lang].token;
  switch (kind) {
    case "piece":
      return t.piece(text, word ?? "") + (again ? ` ${t.again}` : "");
    case "stress":
      return t.stress(word ?? "") + (again ? ` ${t.again}` : "");
    case "end":
      return t.end;
    case "voice":
      return t.voice;
    default:
      return t[kind](text);
  }
}

function HeadLook({ heads, id, onChoose, lang }: { heads: Heads; id: HeadId; onChoose: (id: HeadId) => void; lang: Lang }) {
  const t = UI[lang];
  const { top, now, other } = heads.looks[id[0] * heads.per_layer + id[1]];
  const rows = [
    ...top.map(([token, value]) => ({ name: tokenName(heads.tokens[token], lang), value })),
    { name: t.rest, value: Math.max(0, 100 - top.reduce((sum, [, v]) => sum + v, 0)) },
  ];
  return (
    <section aria-label={t.head(...id)} className="flex min-w-0 flex-1 flex-col gap-3 max-sm:contents">
      <div className="head-now">
        <div className="flex gap-4">
          <Pick label={t.layer} count={heads.layers} value={id[0]} onPick={(layer) => onChoose([layer, id[1]])} />
          <Pick label={t.headWord} count={heads.per_layer} value={id[1]} onPick={(head) => onChoose([id[0], head])} />
        </div>
        <p>
          <strong className="tabular-nums">{percent(now, lang)}</strong> {t.nowShare}.
          <br />
          <strong className="tabular-nums">{percent(other, lang)}</strong> {t.otherShare}.
        </p>
      </div>
      <p className="text-sm text-muted-foreground">{t.looksMost}:</p>
      <ul className="flex flex-col gap-2 text-sm">
        {rows.map(({ name, value }, i) => (
          <li key={i} className="flex flex-col gap-0.5">
            <span className="flex justify-between gap-3">
              <span className="min-w-0">{name}</span>
              <span className="tabular-nums">{percent(value, lang)}</span>
            </span>
            <span aria-hidden="true" className="h-1.5 bg-muted">
              <span className="block h-full bg-primary" style={{ width: `${value}%` }} />
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** The same choice as in the map, in a size for a finger. */
function Pick({ label, count, value, onPick }: { label: string; count: number; value: number; onPick: (n: number) => void }) {
  return (
    <label className="flex items-center gap-2 font-serif text-lg">
      {label}
      <select
        className="h-11 rounded border border-input bg-card px-2 font-sans text-base tabular-nums"
        value={value}
        onChange={(event) => onPick(Number(event.target.value))}
      >
        {Array.from({ length: count }, (_, n) => (
          <option key={n}>{n}</option>
        ))}
      </select>
    </label>
  );
}
