import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { outbox, useAsked, useSaves } from "../answers";
import { SoundsWrong } from "../answers/SoundsWrong";
import { makeSession, parseQuestions, type Item, type Questions } from "../choose/session";
import { UI } from "../i18n";
import { useJson } from "../song/useJson";
import type { Lang } from "../types";
import { PageTitle } from "./PageTitle";

const DEVICES = ["headphones", "speakers", "laptop"] as const;
type Device = (typeof DEVICES)[number];

/** Each recording must have sounded this long before an answer counts. */
const ENOUGH_S = 3;

export function Choose({ lang }: { lang: Lang }) {
  const t = UI[lang];
  const saves = useSaves();
  const asked = useAsked();
  const list = useJson(saves ? "choose/index.json" : "", parseQuestions);
  if (!asked) return <p role="status">{t.loadingPage}</p>;
  if (!saves || list.failed) {
    return (
      <>
        <PageTitle tab={`${t.choose} | ${t.title}`}>{t.choose}</PageTitle>
        <p role="status">{t.chooseNotHere}</p>
      </>
    );
  }
  if (!list.data) return <p role="status">{t.loadingPage}</p>;
  return <Rounds questions={list.data} lang={lang} />;
}

function Rounds({ questions, lang }: { questions: Questions; lang: Lang }) {
  const t = UI[lang];
  const [device, setDevice] = useState<Device | null>(null);
  const [items, setItems] = useState<Item[]>(() => makeSession(questions));
  const [at, setAt] = useState(0);
  const title = <PageTitle tab={`${t.choose} | ${t.title}`}>{t.choose}</PageTitle>;

  if (!device) {
    return (
      <>
        {title}
        <p className="prose-line text-lg">{t.chooseIntro(items.length)}</p>
        <section className="flex flex-col gap-3">
          <h2 id="device" className="font-serif text-xl">
            {t.listeningOn}
          </h2>
          <div role="group" aria-labelledby="device" className="flex flex-wrap gap-2">
            {DEVICES.map((d) => (
              <Button key={d} variant="outline" className="h-auto min-h-11 px-4 py-2 whitespace-normal" onClick={() => setDevice(d)}>
                {t.devices[d]}
              </Button>
            ))}
          </div>
        </section>
      </>
    );
  }
  if (at === items.length) {
    return (
      <>
        {title}
        <p role="status" className="prose-line text-lg">
          {t.chooseDone}
        </p>
        <Button
          className="min-h-11 self-start px-5"
          onClick={() => {
            setItems(makeSession(questions));
            setAt(0);
          }}
        >
          {t.chooseMore}
        </Button>
      </>
    );
  }
  return (
    <>
      {title}
      <Question key={at} item={items[at]} number={at + 1} total={items.length} device={device} lang={lang} onDone={() => setAt(at + 1)} />
    </>
  );
}

function Question({
  item,
  number,
  total,
  device,
  lang,
  onDone,
}: {
  item: Item;
  number: number;
  total: number;
  device: Device;
  lang: Lang;
  onDone: () => void;
}) {
  const t = UI[lang];
  const takes = item.kind === "pair" ? [item.a, item.b] : [item.take];
  const { audio, playing, current, heard, failed, play, pause } = useTakes(takes);
  const [answer, setAnswer] = useState<string | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  // The first question comes from a button on another screen as well: reading starts at the question.
  useEffect(() => heading.current?.focus({ preventScroll: true }), []);

  const enough = heard.every((s) => s >= ENOUGH_S);
  const options: { value: string; label: string }[] =
    item.kind === "pair"
      ? [
          { value: item.a, label: t.better("A") },
          { value: item.b, label: t.better("B") },
          { value: "same", label: t.noDifference },
        ]
      : [
          ...item.choices.map((value) => ({ value, label: t.genres[value as keyof typeof t.genres] ?? value })),
          { value: "none", label: t.noneOfThese },
        ];

  const next = () => {
    const detail = { on: device, heard: heard.map((s) => Math.round(s)) };
    if (item.kind === "pair") {
      void outbox.record(lang, "pair", item.question, answer!, { ...detail, a: item.a, b: item.b, repeat: item.repeat });
    } else {
      void outbox.record(lang, "genre", "genre", answer!, { ...detail, take: item.take });
    }
    onDone();
  };

  return (
    <section className="flex flex-col gap-5">
      <p className="text-sm text-muted-foreground">{t.questionOf(number, total)}</p>
      <h2 ref={heading} tabIndex={-1} id="question" className="font-serif text-2xl outline-none">
        {item.kind === "pair" ? t.whichBetter : t.whichGenre}
      </h2>
      {takes.map((name, i) => (
        <audio key={name} ref={audio[i].ref} src={`choose/${name}.m4a`} preload="auto" loop {...audio[i].on} />
      ))}
      {failed ? (
        <div className="flex flex-col items-start gap-3">
          <p role="alert" className="text-destructive">
            {t.chooseBroken}
          </p>
          <Button className="min-h-11 px-5" onClick={onDone}>
            {t.nextQuestion}
          </Button>
        </div>
      ) : (
        <>
          {item.kind === "pair" ? (
            <div role="group" aria-label={t.versions} className="grid grid-cols-2 gap-3">
              {["A", "B"].map((letter, i) => (
                <button
                  key={letter}
                  type="button"
                  className="version-key"
                  aria-label={t.version(letter)}
                  aria-pressed={playing && current === i}
                  onClick={() => play(i)}
                >
                  <span className="font-serif text-2xl">{letter}</span>
                </button>
              ))}
            </div>
          ) : null}
          <Button variant="outline" className="h-11 min-w-28 self-start rounded-full" onClick={() => (playing ? pause() : play(current))}>
            {playing ? t.pause : t.play}
          </Button>
          {heard[current] > 0 && <SoundsWrong lang={lang} place={() => ({ what: `excerpt/${takes[current]}`, second: audio[current].ref.current?.currentTime ?? 0 })} />}
          <p className="prose-line text-muted-foreground">
            {item.kind === "pair" ? t.switchFreely : t.listenGenre} {!enough && (item.kind === "pair" ? t.hearBothFirst : t.hearFirst)}
          </p>
          <div role="group" aria-labelledby="question" className="flex flex-col">
            {options.map(({ value, label }) => (
              <button
                key={value}
                type="button"
                className="answer disabled:cursor-default disabled:opacity-45"
                disabled={!enough}
                aria-pressed={answer === value}
                onClick={() => setAnswer(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <Button className="min-h-11 self-start px-5" disabled={answer === null} onClick={next}>
            {number === total ? t.finish : t.nextQuestion}
          </Button>
        </>
      )}
    </section>
  );
}

/** One or two recordings, of which one sounds at a time; going to the other one carries on at the same second. */
function useTakes(names: string[]) {
  const refs = [useRef<HTMLAudioElement>(null), useRef<HTMLAudioElement>(null)];
  const last = useRef([0, 0]);
  const [current, setCurrent] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [heard, setHeard] = useState(() => names.map(() => 0));
  const [failed, setFailed] = useState(false);
  /** The one that should be sounding: the other one's pause is only the switch. */
  const active = useRef(0);
  const fail = () => {
    for (const ref of refs) ref.current?.pause();
    setPlaying(false);
    setFailed(true);
  };

  const play = (i: number) => {
    const next = refs[i].current!;
    const old = refs[current].current!;
    if (i !== current) {
      active.current = i;
      old.pause();
      const at = old.currentTime;
      next.currentTime = at;
      // Phones load nothing before the first tap, and may forget the place then.
      if (next.readyState === 0) next.addEventListener("loadedmetadata", () => (next.currentTime = at), { once: true });
      last.current[i] = old.currentTime;
      setCurrent(i);
    }
    setPlaying(true);
    next.play()?.catch((error: unknown) => {
      // Another key was pressed before this one could start.
      if ((error as DOMException)?.name === "AbortError") return;
      console.error(error);
      fail();
    });
  };
  const pause = () => {
    refs[current].current!.pause();
    setPlaying(false);
  };
  const audio = names.map((_, i) => ({
    ref: refs[i],
    on: {
      onTimeUpdate: (event: { currentTarget: HTMLAudioElement }) => {
        const now = event.currentTarget.currentTime;
        const step = now - last.current[i];
        last.current[i] = now;
        // A jump back is the loop, a long one a switch: neither was heard.
        if (step > 0 && step < 1.5) setHeard((h) => h.map((s, j) => (j === i ? s + step : s)));
      },
      onPlay: () => i === active.current && setPlaying(true),
      // Also a call or a headset key, not only our button.
      onPause: () => i === active.current && setPlaying(false),
      onError: fail,
    },
  }));
  return { audio, playing, current, heard, failed, play, pause };
}
