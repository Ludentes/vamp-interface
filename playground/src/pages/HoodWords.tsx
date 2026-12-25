import { useEffect, useMemo, useRef, useState } from "react";
import { Blocks } from "../hood/Blocks";
import { HeadMap } from "../hood/HeadMap";
import { asSong, parseWordsData, parseWordsPage, percent, type HeadId, type WordsData, type WordsPage } from "../hood/hood";
import { UI } from "../i18n";
import { Deck, type Version } from "../player/Deck";
import { useKeys } from "../player/useKeys";
import { usePlayer } from "../player/usePlayer";
import { useJson } from "../song/useJson";
import { CheckAnswer } from "./CheckAnswer";
import { PageTitle } from "./PageTitle";
import { clock } from "./StepAudio";
import type { Lang } from "../types";

const LETTERS = ["A", "B", "C"] as const;
const KEY_STEP_S = 4;

/** "Where do the words live?": the first page under the hood. */
export function HoodWords({ lang }: { lang: Lang }) {
  const t = UI[lang];
  const page = useJson("hood/words.json", parseWordsPage);
  const data = useJson("hood/words.data.json", parseWordsData);
  if (page.failed || data.failed) {
    return (
      <p role="alert" className="text-destructive">
        {t.noHood}
      </p>
    );
  }
  if (!page.data || !data.data) return <p role="status">{t.loadingPage}</p>;
  return <Body page={page.data} data={data.data} lang={lang} />;
}

function Body({ page, data, lang }: { page: WordsPage; data: WordsData; lang: Lang }) {
  const t = UI[lang];
  const song = useMemo(() => asSong(data.versions), [data]);
  const { engine, state } = usePlayer(song, "hood/");
  /** null: not answered yet; -1: skipped. */
  const [answer, setAnswer] = useState<number | null>(null);
  const revealed = answer !== null;
  const revealRef = useRef<HTMLHeadingElement>(null);
  const ids = useMemo(() => song.variants.map((v) => v.id), [song]);
  useKeys(engine, ids, KEY_STEP_S);

  // The excerpt goes round, so that the versions can be compared without pressing play again.
  useEffect(() => {
    engine?.setLoop([0, song.length_q]);
  }, [engine, song]);
  useEffect(() => {
    if (revealed) revealRef.current?.focus({ preventScroll: true });
  }, [revealed]);

  const versions: Version[] = LETTERS.map((letter, i) => ({
    id: letter,
    letter,
    label: revealed ? page.labels[i][lang] : undefined,
  }));
  const { heads } = data;
  // The crosses follow the version that plays. If a sound is missing, its version cannot be chosen there, so choose by the map.
  const deaf = state.status === "error" || state.failed.length > 0;
  const [crossed, setCrossed] = useState("B");
  const shown = deaf ? crossed : state.variantId;
  const off: HeadId[] = shown === "B" || shown === "C" ? heads.off[shown] : [];

  return (
    <>
      <PageTitle tab={`${page.title[lang]} | ${t.hood}`}>{page.question[lang]}</PageTitle>
      <div className="flex flex-col gap-3">
        <Blocks blocks={page.intro} lang={lang} />
        <p className="text-muted-foreground">{t.listen}</p>
        {(state.status === "idle" || state.status === "loading") && <p role="status">{t.loadingPage}</p>}
        {(state.status === "error" || state.failed.length > 0) && (
          <p role="alert" className="text-destructive">
            {state.status === "error" ? t.hoodNoAudio : t.broken(state.failed.join(", "))}
          </p>
        )}
      </div>
      <section aria-label={t.player} className="deck -my-5">
        <Deck
          engine={engine}
          state={state}
          song={song}
          versions={versions}
          place={(q) => t.timeOf(clock(q), clock(song.length_q))}
          lang={lang}
        />
      </section>
      <p className="hidden text-xs text-muted-foreground sm:block">{t.hoodKeys}</p>

      <section className="flex flex-col gap-3 border-t border-border pt-6">
        <h2 id="listening-question" className="font-serif text-xl">
          {page.listening_question[lang]}
        </h2>
        <div id="answers" role="group" aria-labelledby="listening-question" className="flex flex-col">
          {page.choices.map((choice, i) => (
            <button key={i} type="button" className="answer" aria-pressed={answer === i} onClick={() => setAnswer(i)}>
              {choice[lang]}
            </button>
          ))}
          {!revealed && (
            <button type="button" className="link self-start py-3 text-sm" onClick={() => setAnswer(-1)}>
              {t.skip}
            </button>
          )}
        </div>
      </section>

      {revealed && (
        <>
          <section className="flex flex-col gap-4 motion-safe:animate-in motion-safe:fade-in motion-safe:duration-500">
            <h2 ref={revealRef} tabIndex={-1} className="font-serif text-2xl outline-none">
              {t.whatChanged}
            </h2>
            {answer >= 0 && <p className="prose-line font-semibold">{page.choices[answer].reply[lang]}</p>}
            <ul aria-label={t.which}>
              {versions.map((v) => (
                <li key={v.id}>
                  <strong>{v.letter}</strong>: {v.label}
                </li>
              ))}
            </ul>
            <Blocks blocks={page.reveal} lang={lang} />
          </section>

          <section className="flex flex-col gap-4">
            <h2 className="font-serif text-2xl">{t.theNumbers}</h2>
            <Scores data={data} what="words" lang={lang} />
            <Scores data={data} what="tune" lang={lang} />
            <Blocks blocks={page.numbers} lang={lang} />
          </section>

          <section className="flex flex-col gap-4">
            <h2 className="font-serif text-2xl">{t.theMap}</h2>
            <Blocks blocks={page.map} lang={lang} />
            {deaf && (
              <div role="group" aria-label={t.crossesFor} className="flex items-center gap-2">
                <span>{t.crossesFor}</span>
                {LETTERS.map((letter) => (
                  <button
                    key={letter}
                    type="button"
                    aria-pressed={crossed === letter}
                    className="size-11 rounded border border-input bg-card font-serif aria-pressed:bg-primary aria-pressed:text-primary-foreground"
                    onClick={() => setCrossed(letter)}
                  >
                    {letter}
                  </button>
                ))}
              </div>
            )}
            <HeadMap heads={heads} off={off} lang={lang} />
            <HeadList data={data} lang={lang} />
            <Blocks blocks={page.after_map} lang={lang} />
          </section>

          <section className="flex flex-col gap-4">
            <h2 className="font-serif text-2xl">{t.whatItShows}</h2>
            <Blocks blocks={page.limits} lang={lang} />
            <div className="border-l-4 border-primary pl-4">
              <h3 className="font-serif text-xl">{t.inAnLlm}</h3>
              <Blocks blocks={[page.llm]} lang={lang} />
            </div>
          </section>

          <section className="flex flex-col items-start gap-3 border-t border-border pt-6">
            <h2 className="font-serif text-xl">{t.tryYourself}</h2>
            <p className="prose-line">{page.check[lang]}</p>
            <CheckAnswer answer={page.check_answer} lang={lang} />
          </section>
        </>
      )}

      <nav className="flex flex-col items-start gap-1 border-t border-border pt-4">
        <a className="link py-1 text-lg" href="#/hood">
          {t.backToWay}
        </a>
        <a className="link py-1 text-sm" href="#/">
          {t.hoodToMusic}
        </a>
      </nav>
    </>
  );
}

/** One measure of the three versions, for every song. */
function Scores({ data, what, lang }: { data: WordsData; what: "words" | "tune"; lang: Lang }) {
  const t = UI[lang];
  return (
    <table className="w-full table-fixed text-sm tabular-nums">
      <caption className="pb-1 text-left text-base font-semibold">{what === "words" ? t.wordsHeard : t.notesRight}</caption>
      <thead>
        <tr className="border-b border-input align-bottom">
          <th scope="col" className="w-2/5 py-1 pr-2 text-left font-normal text-muted-foreground">
            {t.song}
          </th>
          {LETTERS.map((letter) => (
            <th key={letter} scope="col" className="py-1 text-right font-serif text-base">
              {letter}
            </th>
          ))}
          {what === "tune" && (
            <th scope="col" className="py-1 pl-1 text-right text-xs font-normal text-muted-foreground">
              {t.shuffled}
            </th>
          )}
        </tr>
      </thead>
      <tbody>
        {data.songs.map((song) => (
          <tr key={song.id} className="border-b border-border">
            <th scope="row" className="py-1.5 pr-2 text-left font-normal">
              {t.hoodSongs[song.id]}
            </th>
            {LETTERS.map((letter) => (
              <td key={letter} className={`text-right ${what === "words" && letter === "B" ? "font-bold" : ""}`}>
                {percent(song[what][letter], lang)}
              </td>
            ))}
            {what === "tune" && <td className="text-right text-muted-foreground">{percent(song.shuffled, lang)}</td>}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function HeadList({ data: { heads }, lang }: { data: WordsData; lang: Lang }) {
  const t = UI[lang];
  const groups = [heads.off.B, heads.off.C];
  const listed = new Set(groups.flat().map(String));
  const rest = heads.share.flatMap((row, l) => row.filter((_, h) => !listed.has(String([l, h]))));
  return (
    <details className="text-sm">
      <summary className="cursor-pointer py-1">{t.asList}</summary>
      <div className="grid grid-cols-1 gap-4 pt-2 sm:grid-cols-2">
        {groups.map((group, i) => (
          <ul key={i} aria-label={LETTERS[i + 1]}>
            <li className="font-serif text-lg" aria-hidden="true">
              {LETTERS[i + 1]}
            </li>
            {group.map(([l, h]) => (
              <li key={`${l}.${h}`}>
                {t.head(l, h)}: {percent(heads.share[l][h], lang)}
              </li>
            ))}
          </ul>
        ))}
      </div>
      <p className="pt-2">{t.others(rest.length, percent(Math.max(...rest), lang))}</p>
    </details>
  );
}
