import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { SeekSlider } from "./player/SeekSlider";
import { initialLang, UI } from "./i18n";
import { quartersPerBar } from "./player/engine";
import { usePlayer } from "./player/usePlayer";
import { parseSong } from "./song/parseSong";
import type { Lang, Song } from "./types";

/** `?song=<id>` picks the song; files come from public/songs/<id>/. */
function songId(): string {
  return new URLSearchParams(location.search).get("song") ?? "test-jazz";
}

export default function App() {
  const [lang, setLang] = useState<Lang>(initialLang);
  const [id] = useState(songId);
  const [song, setSong] = useState<Song | null>(null);
  const [songFailed, setSongFailed] = useState(false);
  const baseUrl = `songs/${id}/`;
  const t = UI[lang];

  useEffect(() => {
    document.documentElement.lang = lang;
    document.title = t.title;
  }, [lang, t]);

  useEffect(() => {
    let stale = false;
    (async () => {
      try {
        if (!/^[\w-]+$/.test(id)) throw new Error("bad song id");
        const response = await fetch(`${baseUrl}song.json`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const parsed = parseSong(await response.json());
        if (!stale) setSong(parsed);
      } catch (error) {
        console.error(error);
        if (!stale) setSongFailed(true);
      }
    })();
    return () => {
      stale = true;
    };
  }, [id, baseUrl]);

  return (
    <main className="mx-auto flex max-w-xl flex-col gap-6 p-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-xl font-semibold">{t.title}</h1>
        <Button variant="ghost" size="sm" onClick={() => setLang(lang === "en" ? "ru" : "en")}>
          {t.otherLanguage}
        </Button>
      </header>
      {songFailed ? (
        <p role="alert" className="text-destructive">
          {t.noSong(id)}
        </p>
      ) : song ? (
        <Player song={song} baseUrl={baseUrl} lang={lang} />
      ) : (
        <p role="status">{t.loading}</p>
      )}
    </main>
  );
}

function Player({ song, baseUrl, lang }: { song: Song; baseUrl: string; lang: Lang }) {
  const t = UI[lang];
  const { engine, state, volume, setVolume } = usePlayer(song, baseUrl);
  const [bars, setBars] = useState({ from: "1", to: String(Math.min(4, song.bars)) });

  const usable = state.status === "ready" || state.status === "playing";
  const perBar = quartersPerBar(song.metre);
  const bar = Math.min(Math.floor(state.positionQ / perBar) + 1, song.bars);
  const [from, to] = [Number(bars.from), Number(bars.to)];
  const validLoop = Number.isInteger(from) && Number.isInteger(to) && from >= 1 && from <= to && to <= song.bars;
  const broken = song.variants.filter((v) => state.failed.includes(v.id)).map((v) => v.label[lang]);

  return (
    <>
      {(state.status === "idle" || state.status === "loading") && <p role="status">{t.loading}</p>}
      {state.status === "error" ? (
        <p role="alert" className="text-destructive">
          {t.noAudio}
        </p>
      ) : (
        broken.length > 0 && (
          <p role="alert" className="text-destructive">
            {t.broken(broken.join(", "))}
          </p>
        )
      )}

      <div role="group" aria-label={t.variants} className="flex flex-wrap gap-2">
        {song.variants.map((v) => (
          <Button
            key={v.id}
            variant={v.id === state.variantId ? "default" : "outline"}
            aria-pressed={v.id === state.variantId}
            disabled={!usable || state.failed.includes(v.id)}
            onClick={() => engine?.setVariant(v.id)}
          >
            {v.label[lang]}
          </Button>
        ))}
      </div>

      <div className="flex flex-col gap-3">
        <div className="flex items-center gap-4">
          <Button
            className="w-24"
            disabled={!usable}
            onClick={() => (state.status === "playing" ? engine?.pause() : engine?.play())}
          >
            {state.status === "playing" ? t.pause : t.play}
          </Button>
          <span className="tabular-nums">{t.bar(bar, song.bars)}</span>
        </div>
        <SeekSlider
          label={t.position}
          positionQ={state.positionQ}
          lengthQ={song.length_q}
          disabled={!usable}
          onSeek={(q) => engine?.seek(q)}
        />
      </div>

      <form
        aria-label={t.loop}
        className="flex flex-wrap items-end gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          if (state.loop) engine?.setLoop(null);
          else if (validLoop) engine?.setLoop([(from - 1) * perBar, to * perBar]);
        }}
      >
        {(["from", "to"] as const).map((end) => (
          <label key={end} className="flex flex-col text-sm">
            {end === "from" ? t.fromBar : t.toBar}
            <input
              type="number"
              min={1}
              max={song.bars}
              value={bars[end]}
              disabled={!usable || state.loop !== null}
              onChange={(event) => setBars({ ...bars, [end]: event.target.value })}
              className="h-9 w-20 rounded-md border border-input px-2 disabled:opacity-50"
            />
          </label>
        ))}
        <Button type="submit" variant={state.loop ? "default" : "outline"} disabled={!usable || (!state.loop && !validLoop)}>
          {state.loop ? t.loopOff : t.loopOn}
        </Button>
        {!state.loop && !validLoop && <p className="w-full text-sm text-destructive">{t.badLoop(song.bars)}</p>}
      </form>

      {(["voice", "band"] as const).map((part) => (
        <div key={part} className="flex flex-col gap-2 text-sm">
          <span>{t[part]}</span>
          <Slider
            thumbLabel={t[part]}
            max={100}
            value={[volume[part] * 100]}
            disabled={!usable}
            onValueChange={([v]) => setVolume(part, v / 100)}
          />
        </div>
      ))}
    </>
  );
}
