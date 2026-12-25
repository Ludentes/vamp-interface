import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { SoundsWrong } from "../answers/SoundsWrong";
import { UI } from "../i18n";
import type { Lang } from "../types";

export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/** One step's recording, with the page's own controls. `seconds` comes from song.json. */
export function StepAudio({
  src,
  name,
  seconds,
  lang,
  onPlay,
}: {
  src: string;
  name: string;
  seconds: number;
  lang: Lang;
  onPlay: (audio: HTMLAudioElement) => void;
}) {
  const t = UI[lang];
  const ref = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [at, setAt] = useState(0);
  const [failed, setFailed] = useState(false);
  const failure = () => {
    setFailed(true);
    setPlaying(false);
  };
  const time = t.timeOf(clock(at), clock(seconds));

  return (
    <div className="flex max-w-md flex-col gap-1">
      <audio
        ref={ref}
        src={src}
        preload="metadata"
        onPlay={(event) => {
          setPlaying(true);
          onPlay(event.currentTarget);
        }}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onTimeUpdate={(event) => setAt(event.currentTarget.currentTime)}
        onError={failure}
      />
      <div className="flex items-center gap-3">
        <Button
          variant="outline"
          className="h-11 min-w-24 rounded-full"
          disabled={failed}
          aria-label={playing ? t.pauseNamed(name) : t.listenStep(name)}
          onClick={() => {
            if (playing) ref.current!.pause();
            else
              ref.current!.play()?.catch((error: unknown) => {
                // A pause while the file was still loading: nothing is wrong with the file.
                if ((error as DOMException)?.name !== "AbortError") failure();
              });
          }}
        >
          {playing ? t.pause : t.play}
        </Button>
        <input
          type="range"
          className="min-w-0 flex-1 accent-primary"
          aria-label={t.positionIn(name)}
          aria-valuetext={time}
          min={0}
          max={seconds}
          value={at}
          disabled={failed}
          onChange={(event) => {
            const to = Number(event.target.value);
            setAt(to);
            ref.current!.currentTime = to;
          }}
        />
      </div>
      <span className="text-xs tabular-nums text-muted-foreground">{time}</span>
      {/* Only once it has been heard, or a page of steps would be a page of these. */}
      {(playing || at > 0) && <SoundsWrong lang={lang} place={() => ({ what: src, second: ref.current?.currentTime ?? at })} />}
      {failed && (
        <p role="alert" className="text-sm text-destructive">
          {t.audioFailed}
        </p>
      )}
    </div>
  );
}
