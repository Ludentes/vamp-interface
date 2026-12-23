import { describe, expect, it } from "vitest";
import { STEP_LINES } from "./content/stepLines";
import { UI } from "./i18n";

/** Every string the interface can say; functions are called with something to say. */
const said = (value: unknown) =>
  String(typeof value !== "function" ? value : value.length > 1 ? value(1, 2) : value(["x"]));

describe("the two languages", () => {
  it("have the same interface fields", () => {
    expect(Object.keys(UI.en).sort()).toEqual(Object.keys(UI.ru).sort());
  });

  it("the English texts use English quotation marks", () => {
    for (const [key, value] of Object.entries(UI.en)) expect(said(value), key).not.toMatch(/[«»"]/);
    for (const lines of Object.values(STEP_LINES)) {
      for (const [step, line] of Object.entries(lines)) expect(line.en, step).not.toMatch(/[«»]/);
    }
  });
});
