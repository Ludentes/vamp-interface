import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Blocks } from "../hood/Blocks";
import { parseStartData, parseStartPage } from "../hood/hood";
import { UI } from "../i18n";
import { useJson } from "../song/useJson";
import { PageTitle } from "./PageTitle";
import { StepAudio } from "./StepAudio";
import type { Lang } from "../types";

const RECORDING = "songs/umka-jazz/steps/recording.m4a";
const FIRST_PAGE = "words";

/** The way in for a reader who has seen no lesson: one word, its way through the networks, and where to start. */
export function HoodStart({ lang }: { lang: Lang }) {
  const t = UI[lang];
  const page = useJson("hood/start.json", parseStartPage);
  const data = useJson("hood/start.data.json", parseStartData);
  const playing = useRef<HTMLAudioElement | null>(null);
  if (page.failed || data.failed) {
    return (
      <p role="alert" className="text-destructive">
        {t.noHood}
      </p>
    );
  }
  if (!page.data || !data.data) return <p role="status">{t.loadingPage}</p>;
  const { title, question, intro, path, shared, different } = page.data;
  const first = path.find((stop) => stop.page === FIRST_PAGE);
  /** One sound at a time. */
  const only = (audio: HTMLAudioElement) => {
    if (playing.current !== audio) playing.current?.pause();
    playing.current = audio;
  };

  return (
    <>
      <PageTitle tab={`${title[lang]} | ${t.title}`}>{question[lang]}</PageTitle>
      <div className="flex flex-col gap-4">
        <Blocks blocks={intro} lang={lang} />
        <StepAudio src={RECORDING} name={t.wholeSongTitle} seconds={data.data.seconds} lang={lang} onPlay={only} />
        <WordClip span={data.data.word_s} label={t.playWord} onPlay={only} />
      </div>

      <section className="flex flex-col gap-4">
        <h2 className="font-serif text-2xl">{t.theWay}</h2>
        <ol className="word-way">
          {path.map((stop) => (
            <li key={stop.title.en} data-here={stop.page ? true : undefined}>
              <h3 className="font-serif text-lg">
                {stop.page ? (
                  <a className="link" href={`#/hood/${stop.page}`}>
                    {stop.title[lang]}
                  </a>
                ) : (
                  stop.title[lang]
                )}
              </h3>
              <Blocks blocks={[stop.text]} lang={lang} />
            </li>
          ))}
        </ol>
      </section>

      {first && (
        <section className="flex flex-col gap-1 border-l-4 border-primary pl-4">
          <h2 className="text-sm text-muted-foreground">{t.startHere}</h2>
          <a className="font-serif text-2xl text-primary hover:underline" href={`#/hood/${FIRST_PAGE}`}>
            {t.hoodFirst}
          </a>
          <p className="text-sm text-muted-foreground">{t.hoodFirstLine}</p>
        </section>
      )}

      <div className="grid gap-6 sm:grid-cols-2">
        {[
          { title: t.shared, blocks: shared },
          { title: t.different, blocks: different },
        ].map(({ title, blocks }) => (
          <section key={title} className="flex flex-col gap-3">
            <h2 className="border-b border-input pb-1 font-serif text-xl">{title}</h2>
            <Blocks blocks={blocks} lang={lang} />
          </section>
        ))}
      </div>
    </>
  );
}

/** Plays one stretch of the recording. */
function WordClip({ span: [from, to], label, onPlay }: { span: [number, number]; label: string; onPlay: (a: HTMLAudioElement) => void }) {
  const ref = useRef<HTMLAudioElement>(null);
  const timer = useRef(0);
  const [failed, setFailed] = useState(false);
  /** Looks again when the word should be over: the sound may have started later than the clock. */
  const stopAtEnd = (audio: HTMLAudioElement) => {
    window.clearTimeout(timer.current);
    if (audio.paused) return;
    const left = to - audio.currentTime;
    if (left <= 0) audio.pause();
    else timer.current = window.setTimeout(() => stopAtEnd(audio), left * 1000 + 5);
  };
  useEffect(() => () => window.clearTimeout(timer.current), []);
  return (
    <div>
      <audio
        ref={ref}
        src={RECORDING}
        preload="metadata"
        onPlay={(event) => onPlay(event.currentTarget)}
        onPlaying={(event) => stopAtEnd(event.currentTarget)}
        onError={() => setFailed(true)}
      />
      <Button
        variant="outline"
        className="h-11 rounded-full px-5"
        disabled={failed}
        onClick={() => {
          const audio = ref.current!;
          audio.currentTime = from - 0.1; // the first consonant starts before the note
          audio.play()?.catch((error: unknown) => {
            if ((error as DOMException)?.name !== "AbortError") setFailed(true);
          });
        }}
      >
        {label}
      </Button>
    </div>
  );
}
