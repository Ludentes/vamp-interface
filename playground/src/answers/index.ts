import { useEffect, useSyncExternalStore } from "react";
import { createOutbox } from "./outbox";

export const outbox = createOutbox({
  fetch: (url, init) => fetch(url, init),
  storage: { getItem: (key) => localStorage.getItem(key), setItem: (key, value) => localStorage.setItem(key, value) },
});

const RETRY_MS = 30_000;

/** True once it is known that this site saves answers. */
export const useSaves = () => useSyncExternalStore(outbox.subscribe, outbox.saves);

/** Whether that is known yet. */
export const useAsked = () => useSyncExternalStore(outbox.subscribe, outbox.asked);

/** Once for the whole site: keeps sending what waits while the site is open; true once it is known that this site saves answers. */
export function useSavesAnswers(): boolean {
  useEffect(() => {
    const flush = () => void outbox.flush();
    flush();
    window.addEventListener("online", flush);
    document.addEventListener("visibilitychange", flush);
    const timer = setInterval(flush, RETRY_MS);
    return () => {
      window.removeEventListener("online", flush);
      document.removeEventListener("visibilitychange", flush);
      clearInterval(timer);
    };
  }, []);
  return useSaves();
}
