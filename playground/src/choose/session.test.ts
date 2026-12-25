import { expect, test } from "vitest";
import { makeSession, parseQuestions, type Questions } from "./session";

const name = (n: number) => n.toString(16).padStart(12, "0");
const questions: Questions = {
  pairs: ["voice", "rounding", "guide", "words"].map((id, i) => ({
    id,
    takes: [0, 1, 2].map((s) => ({ x: name(100 * i + 2 * s), y: name(100 * i + 2 * s + 1) })),
  })),
  genres: { choices: ["funk", "rock"], takes: [900, 901, 902].map(name) },
};

test("a session: three different pairs, two genres, and the first pair again with its sides swapped", () => {
  for (let i = 0; i < 50; i++) {
    const items = makeSession(questions);
    expect(items.map((x) => x.kind)).toEqual(["pair", "genre", "pair", "genre", "pair", "pair"]);
    const pairs = items.filter((x) => x.kind === "pair");
    expect(new Set(pairs.slice(0, 3).map((p) => p.question)).size).toBe(3);
    expect(pairs[3]).toEqual({ ...pairs[0], a: pairs[0].b, b: pairs[0].a, repeat: true });
    const genres = items.filter((x) => x.kind === "genre");
    expect(genres[0].take).not.toBe(genres[1].take);
  }
});

test("either side can come first, and every take can come up", () => {
  const sessions = Array.from({ length: 400 }, () => makeSession(questions)[0]).filter((x) => x.kind === "pair");
  const xFirst = sessions.filter((p) => questions.pairs.some((q) => q.takes.some((t) => t.x === p.a))).length;
  expect(xFirst / sessions.length).toBeGreaterThan(0.35);
  expect(xFirst / sessions.length).toBeLessThan(0.65);
  expect(new Set(sessions.map((p) => [p.a, p.b].sort().join())).size).toBe(12);
});

test("fewer questions than usual still make a session", () => {
  const items = makeSession({ pairs: [questions.pairs[0]], genres: { choices: [], takes: [] } });
  expect(items.map((x) => x.kind)).toEqual(["pair", "pair"]);
});

test("a broken list is refused", () => {
  expect(() => parseQuestions({ pairs: [] })).toThrow();
  expect(() => parseQuestions({ ...questions, pairs: [{ id: "a", takes: [{ x: "../secret", y: name(1) }] }] })).toThrow();
  expect(parseQuestions(questions)).toEqual(questions);
});
