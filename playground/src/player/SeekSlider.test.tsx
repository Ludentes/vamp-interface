// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, expect, it, vi } from "vitest";
import { SeekSlider } from "./SeekSlider";

beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  const captured = new WeakSet<Element>();
  Element.prototype.setPointerCapture = function () {
    captured.add(this);
  };
  Element.prototype.hasPointerCapture = function () {
    return captured.has(this);
  };
  Element.prototype.releasePointerCapture = function () {
    captured.delete(this);
  };
  Element.prototype.getBoundingClientRect = () => ({ left: 0, width: 100, top: 0, height: 10 }) as DOMRect;
});
afterEach(cleanup);

const pointer = (el: Element, type: string, clientX: number) =>
  fireEvent(el, Object.assign(new MouseEvent(type, { bubbles: true, clientX, button: 0 }), { pointerId: 1 }));

it("moves the thumb while dragging and seeks only on release", () => {
  const seek = vi.fn();
  render(<SeekSlider label="Position" positionQ={0} lengthQ={100} onSeek={seek} />);
  const thumb = screen.getByRole("slider", { name: "Position" });
  const root = thumb.closest("[data-slot=slider]")!;

  pointer(root, "pointerdown", 20);
  pointer(root, "pointermove", 60);
  expect(thumb.getAttribute("aria-valuenow")).toBe("60");
  expect(seek).not.toHaveBeenCalled();
  pointer(root, "pointerup", 60);
  fireEvent(root, new Event("lostpointercapture", { bubbles: true }));
  expect(seek.mock.calls).toEqual([[60]]);
  expect(thumb.getAttribute("aria-valuenow")).toBe("0"); // follows the player again
});
