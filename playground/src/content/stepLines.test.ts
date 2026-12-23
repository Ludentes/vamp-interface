import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { STEP_LINES } from "./stepLines";

// The English song has no song.json until its audio is made: hold its lines to the step files they are read from.
describe("the English song's step lines", () => {
  const folders = ["pipeline/work/umka-jazz-en/steps", "pipeline/work/umka-jazz-en/final"];
  const files = folders.flatMap((folder) => readdirSync(folder).map((name) => [name, `${folder}/${name}`]));
  const texts = Object.fromEntries(
    files.map(([name, path]) => [name.replace(/^\d+_|\.md$/g, ""), readFileSync(path, "utf8")]),
  );

  it("cover every step and still agree with it", () => {
    const lines = STEP_LINES["umka-jazz-en"];
    expect(Object.keys(lines).sort()).toEqual(Object.keys(texts).sort());
    for (const [id, line] of Object.entries(lines)) expect(texts[id], id).toContain(line.from);
  });
});
