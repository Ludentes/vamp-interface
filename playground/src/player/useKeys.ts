import { useEffect } from "react";
import type { PlayerEngine } from "./engine";

/**
 * Space plays and pauses, digits choose a version, arrows move by a bar. Controls that have their
 * own use for a key keep it: fields, other buttons and links keep space, and fields keep arrows.
 */
export function useKeys(engine: PlayerEngine | null, variantIds: string[], perBar: number) {
  useEffect(() => {
    if (!engine) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target as Element;
      if (target.closest("input, textarea, select, audio, [role=radio]")) return;
      const { status, positionQ } = engine.state;
      if (event.key === " ") {
        const ownsSpace = target.closest("button, a, summary");
        if (ownsSpace && !target.closest("[data-space-plays]")) return;
        event.preventDefault(); // also while held, or the page scrolls
        if (event.repeat) return;
        if (status === "playing") engine.pause();
        else engine.play();
      } else if (/^[1-9]$/.test(event.key) && !event.repeat) {
        const id = variantIds[Number(event.key) - 1];
        if (id) engine.setVariant(id);
      } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        // The position slider handles its own arrows (its keyboard step is a bar).
        if (target.closest("[role=slider]")) return;
        event.preventDefault();
        const bar = Math.floor(positionQ / perBar + 1e-6);
        engine.seek((bar + (event.key === "ArrowRight" ? 1 : -1)) * perBar);
      }
    };
    // A button clicks on the release of space: stop that for the buttons where space plays.
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.key === " " && (event.target as Element).closest("[data-space-plays]")) event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [engine, variantIds, perBar]);
}
