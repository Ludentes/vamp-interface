import { useEffect, useLayoutEffect, useState, useSyncExternalStore } from "react";
import { useSavesAnswers } from "./answers";
import { initialLang, UI } from "./i18n";
import { Choose } from "./pages/Choose";
import { Credits } from "./pages/Credits";
import { Home } from "./pages/Home";
import { HoodStart } from "./pages/HoodStart";
import { HoodWords } from "./pages/HoodWords";
import { Lesson } from "./pages/Lesson";
import { SongView } from "./pages/Song";
import { noteNavigation } from "./pages/PageTitle";
import type { Lang } from "./types";

// Routes live in the hash, so that the built folder works on any static host.
const subscribe = (onChange: () => void) => {
  const changed = () => {
    noteNavigation();
    onChange();
  };
  window.addEventListener("hashchange", changed);
  return () => window.removeEventListener("hashchange", changed);
};

export default function App() {
  const [lang, setLang] = useState<Lang>(initialLang);
  const hash = useSyncExternalStore(subscribe, () => location.hash);
  const [, page, id] = /^#\/(lesson|song|hood)\/([\w-]+)/.exec(hash) ?? /^#\/(credits|choose|hood)$/.exec(hash) ?? [];
  const t = UI[lang];
  const saves = useSavesAnswers();

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  // The tab's name while a page has none of its own yet. A layout effect, so that the page's title, set after, wins.
  useLayoutEffect(() => {
    document.title = t.title;
  }, [t, hash]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [hash]);

  const toggle = () => {
    const next = lang === "en" ? "ru" : "en";
    localStorage.setItem("lang", next);
    setLang(next);
  };

  return (
    <div className="mx-auto flex max-w-2xl flex-col gap-6 px-4 pt-3 pb-16">
      <header className="flex flex-wrap items-center justify-between gap-x-4 border-b border-border pb-2 text-sm">
        {page ? (
          <a className="link py-2" href="#/">
            {t.home}
          </a>
        ) : (
          <span className="py-2 font-semibold">{t.title}</span>
        )}
        <button type="button" className="link py-2" onClick={toggle}>
          {t.otherLanguage}
        </button>
      </header>
      <main className="flex flex-col gap-6">
        {page === "lesson" ? (
          <Lesson key={id} id={id} lang={lang} />
        ) : page === "song" ? (
          <SongView key={id} id={id} lang={lang} />
        ) : page === "hood" ? (
          id === "words" ? <HoodWords lang={lang} /> : <HoodStart lang={lang} />
        ) : page === "credits" ? (
          <Credits lang={lang} />
        ) : page === "choose" ? (
          <Choose lang={lang} />
        ) : (
          <Home lang={lang} saves={saves} />
        )}
      </main>
      <footer className="flex flex-col gap-1 border-t border-border pt-2 text-sm">
        {saves && <p className="prose-line text-muted-foreground">{t.answersSaved}</p>}
        <a className="link self-start py-2" href="#/credits">
          {t.credits}
        </a>
      </footer>
    </div>
  );
}
