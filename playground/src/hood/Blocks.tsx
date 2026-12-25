import type { Lang } from "../types";
import type { Block } from "./hood";

/** Paragraphs; one that is empty in this language is left out. */
export function Blocks({ blocks, lang }: { blocks: Block[]; lang: Lang }) {
  return blocks
    .filter((block) => block[lang])
    .map((block, i) => (
      <p key={i} className="prose-line">
        {block[lang]}
      </p>
    ));
}
