import { useEffect, useRef, type ReactNode } from "react";

/** Set by the first change of route: the page as first opened keeps the browser's own focus. */
let moved = false;
export const noteNavigation = () => {
  moved = true;
};

/** A page's h1: names the browser tab, and takes the focus when the reader arrives from another page. */
export function PageTitle({ tab, children, className }: { tab: string; children: ReactNode; className?: string }) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    document.title = tab;
  }, [tab]);
  useEffect(() => {
    if (moved) ref.current?.focus({ preventScroll: true });
  }, []);
  return (
    <h1 ref={ref} tabIndex={-1} className={`font-serif text-3xl leading-tight outline-none sm:text-4xl ${className ?? ""}`}>
      {children}
    </h1>
  );
}
