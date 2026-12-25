"""Shows the built playground and keeps what listeners answer. Needs only Python 3.10 or newer.

  python3 playground/server/serve.py                      # this computer only: http://127.0.0.1:8300
  python3 playground/server/serve.py --host 0.0.0.0       # everybody on the network

Kept: a random number per browser, language, answers, the day. Not kept: names, addresses, clock times."""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sqlite3
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = {"lesson", "pair", "genre", "fault"}
BODY_LIMIT, ANSWER_LIMIT = 64 * 1024, 100
TABLE = """create table if not exists answers (n integer primary key, id text unique not null, listener text not null, lang text not null,
           kind text not null, question text not null, answer text not null, detail text not null, day text not null)"""


def connect(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(db, timeout=10)


def checked(data) -> list[tuple]:
    """The rows to save; ValueError if anything in the message is not as agreed."""
    if not isinstance(data, dict) or not re.fullmatch(r"[0-9a-f]{32}", str(data.get("listener"))) or data.get("lang") not in ("en", "ru"):
        raise ValueError("listener or language")
    answers = data.get("answers")
    if not isinstance(answers, list) or not 1 <= len(answers) <= ANSWER_LIMIT:
        raise ValueError("answers")
    day, rows = datetime.date.today().isoformat(), []
    for a in answers:
        if not isinstance(a, dict) or not isinstance(a.get("id"), str) or not re.fullmatch(r"[\w-]{8,64}", a["id"]) or a.get("kind") not in KINDS:
            raise ValueError("answer")
        if not all(isinstance(a.get(k), str) and 0 < len(a[k]) <= 500 for k in ("question", "answer")):
            raise ValueError("text")
        if any(re.search("[\ud800-\udfff]", x) for x in (a["question"], a["answer"], json.dumps(a.get("detail") or {}, ensure_ascii=False))):
            raise ValueError("broken character")
        if not isinstance(a.get("detail") or {}, dict):
            raise ValueError("detail")
        detail = json.dumps(a.get("detail") or {}, ensure_ascii=False)
        if len(detail) > 2000:
            raise ValueError("detail")
        rows.append((a["id"], data["listener"], data["lang"], a["kind"], a["question"], a["answer"], detail, day))
    return rows


class Handler(SimpleHTTPRequestHandler):
    db: Path
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".m4a": "audio/mp4", ".js": "text/javascript"}
    timeout = 60          # a connection that says nothing is let go

    def list_directory(self, path):
        self.send_error(404)

    def log_message(self, *args) -> None:
        """No list of visitors."""

    def reply(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def refuse(self, status: int, why: str) -> None:
        self.close_connection = True          # the rest of a refused message is not read
        self.reply(status, {"error": why})

    def do_POST(self) -> None:
        if self.path != "/api/answers":
            return self.refuse(404, "no such address")
        if self.headers.get_content_type() != "application/json":
            return self.refuse(415, "JSON only")
        try:
            length = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            return self.refuse(411, "length missing")
        if not 0 <= length <= BODY_LIMIT:
            return self.refuse(413, "too long")
        try:
            rows = checked(json.loads(self.rfile.read(length)))
        except (ValueError, RecursionError) as error:
            return self.refuse(400, str(error)[:100])
        connection = connect(self.db)
        try:
            with connection:
                connection.executemany("insert or ignore into answers (id, listener, lang, kind, question, answer, detail, day) values (?,?,?,?,?,?,?,?)", rows)
        finally:
            connection.close()
        self.reply(200, {"saved": [r[0] for r in rows]})

    def do_GET(self) -> None:
        if self.path == "/api/answers":
            return self.reply(200, {"saves": True})
        if not self.part():
            super().do_GET()

    def part(self) -> bool:
        """Answer a request for some bytes of a file, which browsers need to wind a recording."""
        asked = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        path = Path(self.translate_path(self.path))
        if not asked or not any(asked.groups()) or not path.is_file():
            return False
        size, (first, last) = path.stat().st_size, asked.groups()
        start = int(first) if first else max(0, size - int(last))
        end = min(int(last), size - 1) if first and last else size - 1
        if first and last and int(last) < start:
            return False                      # not a valid range: the whole file
        if start >= size:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with path.open("rb") as file:
            file.seek(start)
            left = end - start + 1
            while left and (block := file.read(min(left, 1 << 16))):
                self.wfile.write(block)
                left -= len(block)
        return True

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128          # the default of 5 turns people away when a whole office opens the page

    def handle_error(self, request, client_address) -> None:
        """A visitor who closes the page mid-download is no error; anything else is told without the address."""
        import sys
        import traceback
        if not isinstance(sys.exception() if hasattr(sys, "exception") else sys.exc_info()[1], (ConnectionError, TimeoutError)):
            traceback.print_exc()


def make_server(host: str, port: int, pages: Path, db: Path) -> Server:
    connection = connect(db)
    connection.execute("pragma journal_mode=wal")
    connection.execute(TABLE)
    connection.commit()
    connection.close()
    handler = type("PageHandler", (Handler,), {"db": Path(db)})
    return Server((host, port), lambda *a, **k: handler(*a, directory=str(pages), **k))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--pages", type=Path, default=HERE.parent / "dist")
    ap.add_argument("--answers", type=Path, default=HERE / "answers.sqlite")
    a = ap.parse_args()
    if not (a.pages / "index.html").exists():
        ap.error(f"no page in {a.pages}: run pnpm build in playground/ first")
    server = make_server(a.host, a.port, a.pages, a.answers)
    print(f"http://{a.host}:{a.port}  answers go to {a.answers}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
