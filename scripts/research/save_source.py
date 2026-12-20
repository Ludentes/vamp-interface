#!/usr/bin/env python3
"""Save a fetched web source mechanically: raw bytes, clean text, card, log line.

Usage: save_source.py <archive_dir> <url> [slug]
Writes <archive_dir>/raw/<slug>.<ext>, text/<slug>.txt, cards/<slug>.json,
appends to <archive_dir>/fetch-log.jsonl. Failed fetches are logged too.
"""
import hashlib, json, re, subprocess, sys, datetime, pathlib, html

def main():
    archive = pathlib.Path(sys.argv[1]); url = sys.argv[2]
    slug = sys.argv[3] if len(sys.argv) > 3 else re.sub(r"[^a-zA-Z0-9]+", "-", url.split("://", 1)[-1])[:90].strip("-")
    for d in ("raw", "text", "cards"):
        (archive / d).mkdir(parents=True, exist_ok=True)
    tmp = archive / "raw" / f"{slug}.part"
    r = subprocess.run(["curl", "-sSL", "--max-time", "60", "-A", "Mozilla/5.0 (research-archiver)",
                        "-o", str(tmp), "-w", "%{http_code}\t%{content_type}", url], capture_output=True, text=True)
    code, _, ctype = (r.stdout or "000\t").partition("\t")
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    entry = {"url": url, "slug": slug, "fetched_at": now, "http_status": int(code or 0), "content_type": ctype}
    if r.returncode != 0 or not tmp.exists() or not code.startswith("2"):
        entry["error"] = (r.stderr or "").strip()[:300] or f"http {code}"
        tmp.unlink(missing_ok=True)
    else:
        head = tmp.read_bytes()[:5]
        ext = "pdf" if "pdf" in ctype or head == b"%PDF-" else "json" if "json" in ctype else "html" if "html" in ctype else "txt"
        raw = tmp.with_suffix("." + ext); tmp.replace(raw)
        data = raw.read_bytes()
        entry.update(raw=str(raw.relative_to(archive)), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        if ext == "html":
            t = data.decode("utf-8", "replace")
            t = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", t)
            t = re.sub(r"(?s)<[^>]+>", " ", t); t = html.unescape(t)
            text = re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", t)).strip()
        elif ext == "pdf":
            p = subprocess.run(["pdftotext", "-layout", str(raw), "-"], capture_output=True, text=True)
            text = p.stdout
            if p.returncode != 0:
                entry["text_error"] = f"pdftotext exit {p.returncode}: {p.stderr.strip()[:300]}"
        else:
            text = data.decode("utf-8", "replace")
        (archive / "text" / f"{slug}.txt").write_text(text)
        entry["text"] = f"text/{slug}.txt"
    (archive / "cards" / f"{slug}.json").write_text(json.dumps(entry, indent=2))
    with open(archive / "fetch-log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry))

if __name__ == "__main__":
    main()
