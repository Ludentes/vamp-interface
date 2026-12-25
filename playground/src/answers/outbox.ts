import type { Lang } from "../types";

export type Kind = "lesson" | "pair" | "genre" | "fault";
export type Storage = Pick<globalThis.Storage, "getItem" | "setItem">;

interface Answer {
  id: string;
  lang: Lang;
  kind: Kind;
  question: string;
  answer: string;
  detail?: Record<string, unknown>;
}

const URL = "api/answers";
const WAITING = "answers-waiting";
const LISTENER = "listener";
const SERVER_SEEN = "answers-server";
/** The server takes no more at once. */
const AT_ONCE = 100;
const TIMEOUT_MS = 10_000;
/** The oldest go first when a browser has been offline for very long. */
const MOST_WAITING = 500;

/** Random without `crypto.randomUUID`, which a plain http address does not have. */
const random = () => [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");

/**
 * Keeps each answer in the browser until the server has it. Sending twice does no harm: the server knows an answer by
 * its id. On a site without the server nothing is kept.
 */
export function createOutbox({ fetch, storage }: { fetch: (url: string, init?: RequestInit) => Promise<Response>; storage: Storage }) {
  // Stands in when the browser forbids storage; answers then last as long as the page.
  const memory = new Map<string, string>();
  const read = (key: string) => {
    try {
      return memory.get(key) ?? storage.getItem(key);
    } catch {
      return memory.get(key) ?? null;
    }
  };
  const write = (key: string, value: string) => {
    try {
      storage.setItem(key, value);
      memory.delete(key);
    } catch {
      memory.set(key, value);
    }
  };
  // Read anew each time: another tab may have added to it.
  const waiting = (): Answer[] => {
    try {
      const found = JSON.parse(read(WAITING) ?? "[]");
      return Array.isArray(found) ? found : [];
    } catch {
      return [];
    }
  };
  const drop = (ids: Set<string>) => write(WAITING, JSON.stringify(waiting().filter((a) => !ids.has(a.id))));

  const listeners = new Set<() => void>();
  /** undefined until it is known. */
  let server: boolean | undefined;
  let asked = false;
  let asking: Promise<void> | null = null;
  let sending: Promise<void> | null = null;

  const tell = () => {
    for (const listener of listeners) listener();
  };
  const setServer = (value: boolean) => {
    if (server === value) return;
    server = value;
    tell();
  };

  async function ask() {
    try {
      const response = await fetch(URL, { signal: AbortSignal.timeout(TIMEOUT_MS) });
      // A static host may answer any address with its page.
      const data = response.ok && response.headers.get("Content-Type")?.includes("json") ? await response.json() : null;
      if (data?.saves === true) {
        if (read(SERVER_SEEN) !== "yes") write(SERVER_SEEN, "yes");
        setServer(true);
      } else if (read(SERVER_SEEN) === "yes") {
        setServer(true); // It was here before: a server that is restarting, not a site without one.
      } else {
        setServer(false);
        if (waiting().length) write(WAITING, "[]"); // Given before this was known.
      }
    } catch {
      // No connection: trust what this browser saw last time.
      if (read(SERVER_SEEN) === "yes") setServer(true);
    }
  }
  const known = () => (server === undefined ? (asking ??= ask().finally(() => {
          asking = null;
          asked = true;
          tell();
        })) : Promise.resolve());

  async function send() {
    let atOnce = AT_ONCE;
    for (let left = waiting(); left.length; left = waiting()) {
      // One message has one language.
      const other = left.findIndex((a) => a.lang !== left[0].lang);
      const part = left.slice(0, Math.min(atOnce, other < 0 ? left.length : other));
      const listener = read(LISTENER) ?? random();
      write(LISTENER, listener);
      let response: Response;
      try {
        response = await fetch(URL, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ listener, lang: part[0].lang, answers: part.map(({ lang: _, ...a }) => a) }),
          // Lets the last answer out while the page closes.
          keepalive: true,
          signal: AbortSignal.timeout(TIMEOUT_MS),
        });
      } catch {
        return;
      }
      // A refusal will not change by asking again; anything else (a busy or restarting server) may.
      if (!response.ok && response.status !== 400 && response.status !== 413) return;
      if (!response.ok) {
        // One bad answer spoils its message: send them one by one, so that only that one is given up.
        if (part.length > 1) {
          atOnce = 1;
          continue;
        }
        console.error("answer refused", await response.text());
      }
      // Only what the server itself says it has: a login page or a proxy can also answer "200".
      const saved = response.ok ? await response.json().then((d) => d?.saved, () => null) : part.map((a) => a.id);
      if (!Array.isArray(saved) || !part.some((a) => saved.includes(a.id))) return;
      drop(new Set(saved));
    }
  }
  /** Everything that waits, one message at a time. */
  async function flush(): Promise<void> {
    await known();
    if (!server) return;
    while (sending) await sending;
    if (!waiting().length) return;
    sending = send().finally(() => (sending = null));
    await sending;
  }

  return {
    /** Ask whether this site saves answers, and send what is left from before. */
    start: flush,
    flush,
    async record(lang: Lang, kind: Kind, question: string, answer: string, detail?: Record<string, unknown>) {
      if (server === false) return;
      // Kept before anything is asked, so that closing the page now loses nothing.
      write(WAITING, JSON.stringify([...waiting(), { id: random(), lang, kind, question, answer, detail }].slice(-MOST_WAITING)));
      await flush();
    },
    saves: () => server === true,
    /** The first question to the server has ended, one way or the other. */
    asked: () => asked,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
  };
}
