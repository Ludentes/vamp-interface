/** `public/choose/index.json`, written by playground/pipeline/make_choose.py. Names of excerpts say nothing about them. */
export interface Questions {
  pairs: { id: string; takes: { x: string; y: string }[] }[];
  genres: { choices: string[]; takes: string[] };
}

export type Item =
  | { kind: "pair"; question: string; a: string; b: string; repeat: boolean }
  | { kind: "genre"; take: string; choices: string[] };

const isName = (value: unknown): value is string => typeof value === "string" && /^[0-9a-f]{12}$/.test(value);

export function parseQuestions(data: unknown): Questions {
  const { pairs, genres } = data as Questions;
  const good =
    Array.isArray(pairs) &&
    pairs.length > 0 &&
    pairs.every((p) => typeof p.id === "string" && p.takes.length > 0 && p.takes.every((t) => isName(t.x) && isName(t.y))) &&
    Array.isArray(genres?.choices) &&
    Array.isArray(genres.takes) &&
    genres.takes.every(isName);
  if (!good) throw new Error("not a list of questions");
  return { pairs, genres };
}

const shuffled = <T,>(list: T[], random: () => number): T[] =>
  list
    .map((value) => ({ value, at: random() }))
    .sort((p, q) => p.at - q.at)
    .map(({ value }) => value);

/** Three pairs at most, two genres between them, and at the end the first pair again with its sides swapped. */
export function makeSession({ pairs, genres }: Questions, random: () => number = Math.random): Item[] {
  const one = <T,>(list: T[]) => shuffled(list, random)[0];
  const asked = shuffled(pairs, random)
    .slice(0, 3)
    .map(({ id, takes }) => {
      const [a, b] = shuffled(Object.values(one(takes)), random);
      return { kind: "pair" as const, question: id, a, b, repeat: false };
    });
  const heard = shuffled(genres.takes, random).slice(0, 2);
  const items: Item[] = asked.flatMap((pair, i): Item[] =>
    heard[i] ? [pair, { kind: "genre", take: heard[i], choices: genres.choices }] : [pair],
  );
  const [first] = asked;
  return [...items, { ...first, a: first.b, b: first.a, repeat: true }];
}
