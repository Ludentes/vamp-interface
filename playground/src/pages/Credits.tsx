import { CREDITS } from "../content/credits";
import { UI } from "../i18n";
import type { Lang } from "../types";
import { PageTitle } from "./PageTitle";

export function Credits({ lang }: { lang: Lang }) {
  const t = UI[lang];
  return (
    <>
      <PageTitle tab={`${t.credits} | ${t.title}`}>{t.credits}</PageTitle>
      <p>{t.madeWithAi}</p>
      <ul className="flex flex-col border-t border-border">
        {CREDITS.map(({ what, by, licence, links }) => (
          <li key={what.en} className="flex flex-col gap-1 border-b border-border py-4">
            <span className="text-sm text-muted-foreground">{what[lang]}</span>
            <span lang="en" className="font-semibold">{by}</span>
            <span className="flex flex-wrap gap-x-4 text-sm">
              {licence && <span>{licence[lang]}</span>}
              {links.map(({ name, url }) => (
                <a key={url} className="link" href={url} target="_blank" rel="noreferrer">
                  {name}
                </a>
              ))}
            </span>
          </li>
        ))}
      </ul>
      <p>
        <a className="link" href="licences.txt" target="_blank" rel="noreferrer">
          {t.licences}
        </a>
      </p>
    </>
  );
}
