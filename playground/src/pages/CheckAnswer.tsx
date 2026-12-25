import { useState } from "react";
import { UI } from "../i18n";
import type { Lang, Text } from "../types";

/** The answer to a last question: below its button, and announced when it appears. */
export function CheckAnswer({ answer, lang }: { answer: Text; lang: Lang }) {
  const [shown, setShown] = useState(false);
  return (
    <div className="flex flex-col items-start">
      <button type="button" className="link py-2" aria-expanded={shown} onClick={() => setShown(!shown)}>
        {shown ? UI[lang].hideAnswer : UI[lang].showAnswer}
      </button>
      {/* Present before it is filled, so that screen readers announce it. */}
      <p role="status" className="prose-line">
        {shown && answer[lang]}
      </p>
    </div>
  );
}
