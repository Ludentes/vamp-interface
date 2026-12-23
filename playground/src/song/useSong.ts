import { useEffect, useState } from "react";
import type { Song } from "../types";
import { parseSong } from "./parseSong";

/**
 * The first of these songs that loads: the one in the page's language, then what stands in for it.
 * Nothing of an earlier list is ever returned, so a change of language starts clean.
 */
export function useSong(ids: string[]) {
  const key = ids.join(" ");
  const [result, setResult] = useState<{ key: string; data: Song | null; id: string; failed: boolean }>({
    key: "",
    data: null,
    id: "",
    failed: false,
  });
  useEffect(() => {
    if (!key) return;
    let stale = false;
    const wanted = key.split(" ");
    (async () => {
      for (const [i, id] of wanted.entries()) {
        try {
          const response = await fetch(`songs/${id}/song.json`);
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          const data = parseSong(await response.json());
          if (!stale) setResult({ key, data, id, failed: false });
          return;
        } catch (error) {
          if (i === wanted.length - 1) {
            console.error(id, error);
            if (!stale) setResult({ key, data: null, id, failed: true });
          } else console.warn(`${id} is not there, so ${wanted[i + 1]} stands in`, error);
        }
      }
    })();
    return () => {
      stale = true;
      // What was loaded is for a page that has moved on.
      setResult({ key: "", data: null, id: "", failed: false });
    };
  }, [key]);
  return result.key === key && key ? result : { data: null, id: "", failed: false };
}
