type Kind = "string" | "number" | "boolean" | "object" | "text" | "array";

const record = (v: unknown): Record<string, unknown> =>
  v !== null && typeof v === "object" ? (v as Record<string, unknown>) : {};

/** Field checks for a fetched JSON file; `done` throws one error listing every bad field. */
export function checker(file: string) {
  const bad: string[] = [];
  const need = (owner: unknown, path: string, key: string, kind: Kind) => {
    const v = record(owner)[key];
    const ok =
      kind === "array"
        ? Array.isArray(v)
        : kind === "object"
          ? v !== null && typeof v === "object" && !Array.isArray(v)
          : kind === "text"
            ? typeof record(v).en === "string" && typeof record(v).ru === "string"
            : typeof v === kind;
    if (!ok) bad.push(path + key);
    return v;
  };
  const each = (owner: unknown, path: string, key: string, check: (item: unknown, path: string) => void) => {
    const list = need(owner, path, key, "array");
    if (Array.isArray(list)) list.forEach((item, i) => check(item, `${path}${key}[${i}].`));
  };
  const done = () => {
    if (bad.length) throw new Error(`${file}: bad or missing ${bad.join(", ")}`);
  };
  return { need, each, record, bad, done };
}
