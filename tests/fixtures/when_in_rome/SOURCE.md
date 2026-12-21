# When in Rome subset (test fixture)

Source: https://github.com/MarkGotham/When-in-Rome at commit `1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35` (master on 2026-12-21; commit date
2026-05-27). Fetched 2026-12-21 with `scripts/research/save_source.py` (Kirill's confirmation, plan Task 14, F24);
raw copies, cards and the fetch log are in `docs/research/sources/2026-12-21-music-frameworks/when_in_rome/`.

Licence: the repository's own new analyses, including the OpenScore Lieder analyses by Mark Gotham and colleagues,
are CC BY-SA 4.0 (README, *Licence*; `LICENSE` here quotes it). Only those are in this fixture. Analyses converted
from other sources keep their original licences, so the fetched files below stay out of the fixture.

Used only by `tests/music_spec/test_harmony_corpus.py`; nothing under `scripts/` reads it.

## Files

| fixture file | repository path | sha256 |
|---|---|---|
| `4-Lieder-Op-96-1-Die-Sterne-D-939.rntxt` | `Corpus/OpenScore-LiederCorpus/Schubert,_Franz/4_Lieder,_Op.96/1_Die_Sterne,_D.939/analysis.txt` | fd4b256605033d60029c43bf0d7cdcb245d9cd2d7b7c926b61f1b1e91636ff10 |
| `Die-schone-Mullerin-D-795-12-Pause.rntxt` | `Corpus/OpenScore-LiederCorpus/Schubert,_Franz/Die_schöne_Müllerin,_D.795/12_Pause/analysis.txt` | 87d0baa381c4f7187d73fc7c2fbc977410ab798923c0f956029b2e2e6e98de08 |
| `Die-schone-Mullerin-D-795-18-Trockne-Blumen.rntxt` | `Corpus/OpenScore-LiederCorpus/Schubert,_Franz/Die_schöne_Müllerin,_D.795/18_Trockne_Blumen/analysis.txt` | c920db1776693d5337aac35c5e2d81ae6be678cf888f609e3f33a39e5505af39 |
| `Op-59-3-Du-bist-die-Ruh.rntxt` | `Corpus/OpenScore-LiederCorpus/Schubert,_Franz/Op.59/3_Du_bist_die_Ruh/analysis.txt` | 5d0b74acb0e0a6e80f3b10e61ab264abdeb3a664eb9219c130e11732c4a5c020 |
| `Schwanengesang-D-957-04-Standchen.rntxt` | `Corpus/OpenScore-LiederCorpus/Schubert,_Franz/Schwanengesang,_D.957/04_Ständchen/analysis.txt` | c95db77a203b622e96b0e3ab2dd33cb280ea01c99470d0b3439d033d2b83884b |
| `Schwanengesang-D-957-05-Aufenthalt.rntxt` | `Corpus/OpenScore-LiederCorpus/Schubert,_Franz/Schwanengesang,_D.957/05_Aufenthalt/analysis.txt` | f30506a9b524f714f72be0d56f9c1542120db701902cfec2a0ff8eef9ca99677 |

## Fetched, not in the fixture

| repository path | reason | raw copy |
|---|---|---|
| `Corpus/Early_Choral/Bach,_Johann_Sebastian/Chorales/001/analysis.txt` | a Bach chorale analysis that originated outside the repository (README: Tymoczko's TAOM collection and colleagues): licence not stated as CC BY-SA | `raw/Early-Choral-Bach-Johann-Sebastian-Chorales-001.txt` |
| `Corpus/Early_Choral/Bach,_Johann_Sebastian/Chorales/005/analysis.txt` | a Bach chorale analysis that originated outside the repository (README: Tymoczko's TAOM collection and colleagues): licence not stated as CC BY-SA | `raw/Early-Choral-Bach-Johann-Sebastian-Chorales-005.txt` |
| `Corpus/Early_Choral/Bach,_Johann_Sebastian/Chorales/010/analysis.txt` | a Bach chorale analysis that originated outside the repository (README: Tymoczko's TAOM collection and colleagues): licence not stated as CC BY-SA | `raw/Early-Choral-Bach-Johann-Sebastian-Chorales-010.txt` |
| `Corpus/Early_Choral/Bach,_Johann_Sebastian/Chorales/020/analysis.txt` | a Bach chorale analysis that originated outside the repository (README: Tymoczko's TAOM collection and colleagues): licence not stated as CC BY-SA | `raw/Early-Choral-Bach-Johann-Sebastian-Chorales-020.txt` |
| `Corpus/Early_Choral/Bach,_Johann_Sebastian/Chorales/030/analysis.txt` | a Bach chorale analysis that originated outside the repository (README: Tymoczko's TAOM collection and colleagues): licence not stated as CC BY-SA | `raw/Early-Choral-Bach-Johann-Sebastian-Chorales-030.txt` |
| `Corpus/Early_Choral/Bach,_Johann_Sebastian/Chorales/040/analysis.txt` | a Bach chorale analysis that originated outside the repository (README: Tymoczko's TAOM collection and colleagues): licence not stated as CC BY-SA | `raw/Early-Choral-Bach-Johann-Sebastian-Chorales-040.txt` |
| `Corpus/Piano_Sonatas/Beethoven,_Ludwig_van/Op013(Pathetique)/2/analysis.txt` | CC BY-NC-SA (DCML conversion, non-commercial) | `raw/Piano-Sonatas-Beethoven-Ludwig-van-Op013-Pathetique-2.txt` |
| `Corpus/Piano_Sonatas/Beethoven,_Ludwig_van/Op002_No1/1/analysis.txt` | BPS-FH dataset conversion: licence of the original source | `raw/Piano-Sonatas-Beethoven-Ludwig-van-Op002-No1-1.txt` |
| `Corpus/Piano_Sonatas/Beethoven,_Ludwig_van/Op010_No1/2/analysis.txt` | CC BY-NC-SA (DCML conversion, non-commercial) | `raw/Piano-Sonatas-Beethoven-Ludwig-van-Op010-No1-2.txt` |
| `Corpus/Piano_Sonatas/Beethoven,_Ludwig_van/Op027_No2(Moonlight)/1/analysis.txt` | BPS-FH dataset conversion: licence of the original source | `raw/Piano-Sonatas-Beethoven-Ludwig-van-Op027-No2-Moonlight-1.txt` |
| `Corpus/Piano_Sonatas/Mozart,_Wolfgang_Amadeus/K279/2/analysis.txt` | CC BY-NC-SA (DCML conversion, non-commercial) | `raw/Piano-Sonatas-Mozart-Wolfgang-Amadeus-K279-2.txt` |
| `Corpus/Piano_Sonatas/Mozart,_Wolfgang_Amadeus/K280/2/analysis.txt` | CC BY-NC-SA (DCML conversion, non-commercial) | `raw/Piano-Sonatas-Mozart-Wolfgang-Amadeus-K280-2.txt` |
| `Corpus/Piano_Sonatas/Mozart,_Wolfgang_Amadeus/K281/2/analysis.txt` | CC BY-NC-SA (DCML conversion, non-commercial) | `raw/Piano-Sonatas-Mozart-Wolfgang-Amadeus-K281-2.txt` |
| `Corpus/Piano_Sonatas/Mozart,_Wolfgang_Amadeus/K282/1/analysis.txt` | CC BY-NC-SA (DCML conversion, non-commercial) | `raw/Piano-Sonatas-Mozart-Wolfgang-Amadeus-K282-1.txt` |
