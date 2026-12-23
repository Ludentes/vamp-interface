import { useEffect, useState } from "react";

/** Fetch and check a JSON file of the site. `url` is relative, so the site runs from any folder. */
export function useJson<T>(url: string, parse: (data: unknown) => T): { data: T | null; failed: boolean } {
  const [result, setResult] = useState<{ url: string; data: T | null; failed: boolean }>({
    url,
    data: null,
    failed: false,
  });
  useEffect(() => {
    if (!url) return;
    let stale = false;
    (async () => {
      try {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = parse(await response.json());
        if (!stale) setResult({ url, data, failed: false });
      } catch (error) {
        console.error(url, error);
        if (!stale) setResult({ url, data: null, failed: true });
      }
    })();
    return () => {
      stale = true;
    };
  }, [url, parse]);
  return result.url === url ? result : { data: null, failed: false };
}
