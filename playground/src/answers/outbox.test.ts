import { beforeEach, expect, test, vi } from "vitest";
import { createOutbox, type Storage } from "./outbox";

let store: Map<string, string>;
let storage: Storage;
beforeEach(() => {
  store = new Map();
  storage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => void store.set(k, v) };
});

type Sent = { listener: string; lang: string; answers: { id: string; answer: string }[] };
/** A server that saves, unless told otherwise. */
function server() {
  const sent: Sent[] = [];
  const state = { mode: "saves" as "saves" | "offline" | "static" | "page" | "refuses" };
  const fetch = vi.fn(async (_url: string, init?: RequestInit) => {
    if (state.mode === "offline") throw new TypeError("Failed to fetch");
    const json = (status: number, data: unknown) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
    if (state.mode === "static") return new Response("not found", { status: 404 });
    if (state.mode === "page") return new Response("<!doctype html>", { status: 200, headers: { "Content-Type": "text/html" } });
    if (!init?.method) return json(200, { saves: true });
    if (state.mode === "refuses") return json(400, { error: "answer" });
    const body = JSON.parse(init.body as string) as Sent;
    sent.push(body);
    return json(200, { saved: body.answers.map((a) => a.id) });
  });
  return { sent, state, fetch };
}
const all = (sent: Sent[]) => sent.flatMap((s) => s.answers.map((a) => a.answer));

test("an answer is sent, with one random number per browser", async () => {
  const s = server();
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  expect(box.saves()).toBe(true);
  await box.record("ru", "lesson", "dominant", "A sounds finished");
  await createOutbox({ fetch: s.fetch, storage }).record("en", "lesson", "home", "B");
  expect(all(s.sent)).toEqual(["A sounds finished", "B"]);
  expect(s.sent[0].listener).toMatch(/^[0-9a-f]{32}$/);
  expect(s.sent[1].listener).toBe(s.sent[0].listener);
  expect(s.sent.map((x) => x.lang)).toEqual(["ru", "en"]);
});

test("without a connection answers wait, also over a reload, and go out later in order", async () => {
  const s = server();
  await createOutbox({ fetch: s.fetch, storage }).start();
  s.state.mode = "offline";
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  expect(box.saves()).toBe(true); // it was there before
  await box.record("ru", "lesson", "q1", "first");
  await box.record("en", "lesson", "q2", "second");
  s.state.mode = "saves";
  await createOutbox({ fetch: s.fetch, storage }).start();
  expect(all(s.sent)).toEqual(["first", "second"]);
  expect(s.sent.map((x) => x.lang)).toEqual(["ru", "en"]);
  await createOutbox({ fetch: s.fetch, storage }).start();
  expect(s.sent).toHaveLength(2);
});

test.each(["static", "page"] as const)("a site without the server keeps nothing (%s)", async (mode) => {
  const s = server();
  s.state.mode = mode;
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  await box.record("ru", "lesson", "q", "a");
  expect(box.saves()).toBe(false);
  expect(store.get("answers-waiting") ?? "[]").toBe("[]");
  expect(store.has("listener")).toBe(false);
});

test("an answer given while one is being sent is not lost or sent twice", async () => {
  const s = server();
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  await Promise.all([box.record("ru", "lesson", "q", "1"), box.record("ru", "lesson", "q", "2"), box.record("ru", "lesson", "q", "3")]);
  expect(all(s.sent)).toEqual(["1", "2", "3"]);
});

test("another tab's waiting answers are not wiped", async () => {
  const s = server();
  const [a, b] = [createOutbox({ fetch: s.fetch, storage }), createOutbox({ fetch: s.fetch, storage })];
  await a.start();
  await b.start();
  s.state.mode = "offline";
  await a.record("ru", "lesson", "q", "from a");
  await b.record("ru", "lesson", "q", "from b");
  s.state.mode = "saves";
  await a.flush();
  expect(all(s.sent)).toEqual(["from a", "from b"]);
});

test("an answer the server refuses does not block the ones after it for ever", async () => {
  const s = server();
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  s.state.mode = "refuses";
  await box.record("ru", "lesson", "q", "bad");
  s.state.mode = "saves";
  await box.record("ru", "lesson", "q", "good");
  expect(all(s.sent)).toEqual(["good"]);
});

test("many waiting answers go in parts, and the store does not grow without end", async () => {
  const s = server();
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  s.state.mode = "offline";
  for (let i = 0; i < 510; i++) await box.record("ru", "lesson", "q", String(i));
  s.state.mode = "saves";
  await box.flush();
  expect(Math.max(...s.sent.map((x) => x.answers.length))).toBeLessThanOrEqual(100);
  expect(all(s.sent)).toEqual(Array.from({ length: 500 }, (_, i) => String(i + 10)));
});

test("a browser that forbids storage still sends", async () => {
  const s = server();
  const forbid = () => {
    throw new DOMException("denied", "SecurityError");
  };
  const box = createOutbox({ fetch: s.fetch, storage: { getItem: forbid, setItem: forbid } });
  await box.start();
  await box.record("ru", "lesson", "q", "a");
  expect(all(s.sent)).toEqual(["a"]);
});

test("one refused answer does not take its neighbours with it", async () => {
  const s = server();
  const picky = vi.fn(async (url: string, init?: RequestInit) =>
    init?.body?.toString().includes('"bad"') ? new Response("{}", { status: 400 }) : s.fetch(url, init),
  );
  const box = createOutbox({ fetch: picky, storage });
  await box.start();
  s.state.mode = "offline";
  await box.record("ru", "lesson", "q", "one");
  store.set("answers-waiting", store.get("answers-waiting")!.replace("]", ',{"id":"badbadbad","lang":"ru","kind":"lesson","question":"q","answer":"bad"}]'));
  await box.record("ru", "lesson", "q", "two");
  s.state.mode = "saves";
  await box.flush();
  expect(all(s.sent)).toEqual(["one", "two"]);
  expect(store.get("answers-waiting")).toBe("[]");
});

test("a page that answers 200 but is not our server does not swallow an answer", async () => {
  const s = server();
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  s.state.mode = "page";
  await box.record("ru", "lesson", "q", "a");
  expect(store.get("answers-waiting")).toContain('"a"');
  s.state.mode = "saves";
  await box.flush();
  expect(all(s.sent)).toEqual(["a"]);
});

test("an answer is kept at once, before the server has been asked", () => {
  void createOutbox({ fetch: () => new Promise(() => {}), storage }).record("ru", "lesson", "q", "early");
  expect(store.get("answers-waiting")).toContain("early");
});

test("a server that restarts while the page opens does not cost the answers", async () => {
  const s = server();
  await createOutbox({ fetch: s.fetch, storage }).start();
  s.state.mode = "static";
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  await box.record("ru", "lesson", "q", "a");
  s.state.mode = "saves";
  await box.flush();
  expect(all(s.sent)).toEqual(["a"]);
});

test("with a full storage answers are sent once and not over and over", async () => {
  const s = server();
  const box = createOutbox({ fetch: s.fetch, storage });
  await box.start();
  s.state.mode = "offline";
  await box.record("ru", "lesson", "q", "1");
  storage.setItem = () => {
    throw new DOMException("full", "QuotaExceededError");
  };
  await box.record("ru", "lesson", "q", "2");
  s.state.mode = "saves";
  await box.flush();
  await box.flush();
  expect(all(s.sent)).toEqual(["1", "2"]);
});
