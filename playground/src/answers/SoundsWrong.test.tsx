// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { SoundsWrong } from "./SoundsWrong";

const mock = vi.hoisted(() => ({ saves: true, record: vi.fn() }));
vi.mock("./index", () => ({ useSaves: () => mock.saves, outbox: { record: mock.record } }));
beforeEach(() => {
  mock.saves = true;
  mock.record.mockReset();
});
afterEach(cleanup);
const button = (name: string) => screen.getByRole("button", { name });

test("the second is the one of the first tap, not of the answer", () => {
  let second = 21.34;
  render(<SoundsWrong lang="en" place={() => ({ what: "song/umka", version: "original", second })} />);
  fireEvent.click(button("Something sounds wrong"));
  second = 30;
  expect(document.activeElement).toBe(button("It trembles"));
  fireEvent.click(button("Wrong word"));
  expect(mock.record).toHaveBeenCalledExactlyOnceWith("en", "fault", "song/umka", "word", { version: "original", second: 21.3 });
  expect(screen.getByRole("status").textContent).toMatch(/^Thank you/);
  expect(document.activeElement).toBe(button("Something sounds wrong"));
});

test("a tap by mistake can be taken back", () => {
  render(<SoundsWrong lang="ru" place={() => ({ what: "song/umka", second: 1 })} />);
  fireEvent.click(button("Что-то звучит не так"));
  fireEvent.click(button("Отмена"));
  fireEvent.click(button("Что-то звучит не так"));
  fireEvent.keyDown(document.activeElement!, { key: "Escape" });
  expect(button("Что-то звучит не так")).toBeTruthy();
  expect(mock.record).not.toHaveBeenCalled();
});

test("without a server there is no button", () => {
  mock.saves = false;
  const { container } = render(<SoundsWrong lang="en" place={() => ({ what: "x", second: 0 })} />);
  expect(container.innerHTML).toBe("");
});
