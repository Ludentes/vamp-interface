import json
import sqlite3
import threading
import urllib.error
import urllib.request

import pytest

from playground.server import report, serve


@pytest.fixture
def site(tmp_path):
    pages = tmp_path / "dist"; pages.mkdir(); (pages / "index.html").write_text("<p>page"); (pages / "a.m4a").write_bytes(bytes(range(100)))
    (tmp_path / "secret.txt").write_text("secret")
    server = serve.make_server("127.0.0.1", 0, pages, tmp_path / "answers.sqlite")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", tmp_path / "answers.sqlite"
    server.shutdown(); server.server_close()


def call(url, body=None, **headers):
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    r = urllib.request.Request(url, data, {**({"Content-Type": "application/json"} if data is not None else {}), **headers})
    try:
        with urllib.request.urlopen(r, timeout=5) as f: return f.status, f.read(), f.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def answer(id="aaaaaaaa1", **k):
    return {"id": id, "kind": "lesson", "question": "dominant", "answer": "A sounds finished", **k}


def post(url, *answers, listener="0" * 32, lang="ru"):
    return call(url + "/api/answers", {"listener": listener, "lang": lang, "answers": list(answers)})


def rows(db):
    return sqlite3.connect(db).execute("select listener, lang, kind, question, answer, detail, day from answers order by n").fetchall()


def test_shows_the_page_and_says_that_it_saves(site):
    assert call(site[0] + "/")[1] == b"<p>page"
    assert json.loads(call(site[0] + "/api/answers")[1]) == {"saves": True}


def test_saves_an_answer_once_however_often_it_is_sent(site):
    assert json.loads(post(site[0], answer(), answer("aaaaaaaa2", detail={"s": 3}))[1]) == {"saved": ["aaaaaaaa1", "aaaaaaaa2"]}
    assert post(site[0], answer())[0] == 200
    saved = rows(site[1])
    assert len(saved) == 2 and saved[0][:5] == ("0" * 32, "ru", "lesson", "dominant", "A sounds finished") and json.loads(saved[1][5]) == {"s": 3}
    assert len(saved[0][6]) == 10          # a day, no clock time


@pytest.mark.parametrize("bad", [b"{", b"[]", {"listener": "x", "lang": "ru", "answers": []}, {"listener": "0" * 32, "lang": "de", "answers": []},
                                 {"listener": "0" * 32, "lang": "ru", "answers": [{"id": "aaaaaaaa1"}]}, {"listener": "0" * 32, "lang": "ru", "answers": [answer(kind="other")]},
                                 {"listener": "0" * 32, "lang": "ru", "answers": [answer(answer="x" * 2000)]}, {"listener": "0" * 32, "lang": "ru", "answers": [answer(id=5)]}, {"listener": "0" * 32, "lang": "ru", "answers": [answer(detail=[1])]},
                                 {"listener": "0" * 32, "lang": "ru", "answers": [answer(answer="x\ud800")]}, {"listener": "0" * 32, "lang": "ru", "answers": [answer(f"aaaaaaaa{i}") for i in range(101)]}])
def test_refuses_what_is_not_an_answer_and_saves_none_of_it(site, bad):
    assert call(site[0] + "/api/answers", bad)[0] == 400 and rows(site[1]) == []


def test_refuses_big_bodies_and_other_sites_forms(site):
    assert call(site[0] + "/api/answers", b"x" * 70000)[0] == 413
    assert call(site[0] + "/api/answers", b"{}", **{"Content-Type": "text/plain"})[0] == 415
    assert call(site[0] + "/other", {"a": 1})[0] == 404


def test_recordings_can_be_wound_forward(site):
    status, body, head = call(site[0] + "/a.m4a", Range="bytes=10-19")
    assert (status, body, head["Content-Range"]) == (206, bytes(range(10, 20)), "bytes 10-19/100") and head["Content-Type"] == "audio/mp4"
    assert call(site[0] + "/a.m4a", Range="bytes=90-")[1] == bytes(range(90, 100)) and call(site[0] + "/a.m4a", Range="bytes=-5")[1] == bytes(range(95, 100))
    assert call(site[0] + "/a.m4a", Range="bytes=100-")[0] == 416 and call(site[0] + "/a.m4a", Range="bytes=5-2")[0] == 200
    assert call(site[0] + "/a.m4a")[1] == bytes(range(100))


def test_nothing_outside_the_page_folder(site):
    for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/../answers.sqlite"):
        assert call(site[0] + path)[0] == 404


def test_visitors_are_not_logged(site, capfd):
    call(site[0] + "/"); call(site[0] + "/missing"); post(site[0], answer())
    out = capfd.readouterr(); assert out.out + out.err == ""


def test_many_at_once(site):
    ts = [threading.Thread(target=post, args=(site[0], answer(f"bbbbbbb{i:03d}")), kwargs={"listener": f"{i:032x}"}) for i in range(40)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(rows(site[1])) == 40


def test_report_counts_people_and_their_last_answer(site):
    post(site[0], answer("aaaaaaaa1"), answer("aaaaaaaa2", answer="B sounds finished")); post(site[0], answer("aaaaaaaa3"), listener="1" * 32)
    text = report.report(site[1])
    assert "2 people" in text and "| dominant | ru | A sounds finished | 1 |" in text and "| dominant | ru | B sounds finished | 1 |" in text
    assert "0" * 32 not in text


def test_folders_are_not_listed(site, tmp_path):
    (tmp_path / "dist/songs").mkdir()
    assert call(site[0] + "/songs/")[0] == 404
