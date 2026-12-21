---
status: live
topic: music-generation
---

# Jazz and electro-swing style profile: computable rules for the staged composer

Research for the *Jazz style profile* backlog item (`docs/music-backlog.md`). Scope update from the user on
2026-12-21: the first jazz target is **electro-swing in the manner of Parov Stelar** (swing-era material over
house production). The general jazz findings are kept; electro-swing comes first in *Rules for our jazz profile*.
This report describes the genre only. It does not quote or copy any artist's songs.

Tags: [paper] peer-reviewed or academic text; [web] web page, tutorial or encyclopedia; [code] source code or
software docs; [inference] my reasoning, not stated by a source. The slug in brackets after a claim names the
saved copy under `text/<slug>.txt` (raw copy in `raw/`, card in `cards/`, all fetches in `fetch-log.jsonl`).

## Summary

- **Swing is tempo-dependent and part-dependent.** Drummers' ride cymbal ratio goes from about 1:1 at fast tempos
  to almost 3.5:1 at slow ones; soloists swing much less, mostly below 1.5:1, and delay their downbeats by about
  30 ms while keeping offbeats in sync with the band. The textbook 2:1 is "rather a myth" for soloists. So the
  voice should get a light swing (about 1.3 to 1.5) and the drums a heavier one.
- **Electro-swing is different again.** It is house tempo (roughly 115 to 130 bpm), a straight four-on-the-floor
  kick, clap or snare on 2 and 4, and swing applied as a DAW groove (55 to 65 %, often on 16ths) to hats and
  percussion only. The harmony leans minor (89 % minor in one small Parov Stelar sample), with short looped
  progressions, minor 6 chords, dominant 7ths and diminished passing chords. Form is a dance arrangement:
  intro, sections in multiples of 8 bars, a breakdown and a drop.
- **Pushes are normal in this music and are understood as belonging to the next strong beat.** In a rock corpus
  22.8 % of stressed syllables are syncopated at the eighth level and 77 % of those sit just before a strong
  beat; a 19th-century English song corpus has none. The anticipatory kind first appears in ragtime. I found no
  corpus number for sung jazz standards. Our `stress_on_beat` check should count a stressed syllable that lands
  one eighth (or one sixteenth) before a beat, with nothing on that beat, as on that beat.
- **Backbeat lives in the drums and comping, not in the melody's metric grid.** Beat 1 is still where chords
  change and roots sound. Our `weight()` can stay as it is; the accompaniment gets the 2 and 4.
- **Jazz harmony fits our role model with a few additions:** bII7 (tritone sub) and bVII7 (backdoor) as dominants,
  ii–V–I as the main cadence, I6, I6/9 and Imaj7 as stable tonics, 9th and 13th (and #11) as chord tones by
  chord quality, natural 11 over major and dominant chords as an avoid note, and the leading tone free to stay
  as the 7th of Imaj7. "Start on I" should be off for jazz standards.
- **Accompaniment rules are well defined:** walking bass (root on 1, chord or scale tones on 2 and 3, chromatic
  approach on 4), rootless voicings of 3, 7, 9 and 13, stride left hand (bass on 1 and 3, chord on 2 and 4),
  Charleston comping. Impro-Visor's style file is a compact model of what a "style" needs; MMA has a small,
  readable swing module (GPL). There is no reusable jazz walking-bass library worth adopting.
- **ACE-Step boundary (inference):** cover mode passes the guide as 5 Hz codes (200 ms frames). At 124 bpm a
  16th-note swing shift is 12 to 24 ms and a full 2:1 eighth shift is 81 ms, so swing micro-timing in the guide
  probably does not survive; ACE's own groove must come from the caption. The guide must carry pitch, syllable
  onsets (including pushes, which are 120 to 240 ms and do survive), chords and the section plan.

## Swing timing

### Swing ratio against tempo

- Drummers' ride cymbal: swing ratio about 1:1 at fast tempos, rising to almost 3.5:1 at slow tempos; the short
  note stays near 100 ms at medium to fast tempos (Friberg and Sundström; four drummers: Williams, DeJohnette,
  Watts, Nussbaum). Listeners adjusting a synthetic trio (34 listeners) preferred the same trend: higher ratio at
  slower tempo [web: friberg-asa-137; paper: Friberg & Sundström 2002, Music Perception 19(3) 333–349].
- In medium tempi the drummer's ratio is always above 2 and the soloist's always below 2; soloists are delayed
  relative to the drummer on the downbeat and synchronized on the upbeat [web: kth-ensemble-swing].
- Honing and de Haas (2008): drummers control swing precisely and adapt it to tempo, but the short note scales
  linearly with beat duration (r = .94), without the 100 ms floor; swing ratio does not scale linearly with tempo
  [paper: honing-dehaas-2008].
- Weimar Jazz Database, 456 solos (Nelias et al. 2022): "Most [soloists] use swing ratios that are below 1.5";
  the triplet 2:1 feel "is rather a myth as far as soloists are concerned". Above 160 bpm the soloist ratio falls
  with tempo; below 160 bpm it also falls as tempo falls, the opposite of drummers [paper: nelias-2022-html].
  Corcoran and Frieler (2021, Music Perception 38(4) 372–385) found qualitatively similar results with a
  different method (only the bibliographic record could be fetched; 403 on the paper) [paper:
  nelias-2022-html; corcoran-frieler-2021-record failed].
- Benadon (2006): beat-upbeat ratio (BUR) bands: even about 1.0, low about 1.1–1.3, high 1.4 and above; no
  systematic tempo dependence in his sample except that soloists "iron out" eighths at very fast tempos and a
  12/8 feel is more common at slow tempos; at 120 bpm the gap between BUR 1.0 and 1.2 is only 23 ms
  [paper: benadon-2006-slicing-the-beat].
- Butterfield (2011): soloists' relatively straight eighths sustain forward momentum; drummers' triplet-like
  eighths make the quarter-note beat audible. He cites studies with soloist averages around 1.58–1.74 and one
  where 79 % of measured BURs fell in 0.9–1.4 (the text extraction is garbled; treat these as approximate)
  [paper: butterfield-2011-why-swing].
- Teaching texts give 2:1 as the norm but note that "faster tempos tend to be more straight and slower tempos
  tend to employ a more dramatic swing" [web: omt-swing-rhythms]; Wikipedia lists 3:2, 2:1 and 3:1 as the
  range [web: wiki-swing-performance].

### Swing as a production parameter (percent notation)

- Roger Linn's convention, adopted by most drum machines and DAWs: the swing percent is the first note's share of
  the pair. 50 % = straight, 66 % = perfect triplet swing; 54 % "loosens" straight 16ths without sounding swung;
  a 90 bpm groove feels looser at 62 % than at 66 %; useful range 50 to about 70 % [web: attack-roger-linn-swing].
- Conversion (ratio = p / (100 − p)) [inference]: 54 % → 1.17, 55 % → 1.22, 58 % → 1.38, 60 % → 1.50,
  62 % → 1.63, 65 % → 1.86, 66 % → 1.94, 67 % → 2.03.
- Not all DAWs use this scale: in FL Studio and Cubase 0 % equals 50 % in Logic/MPC (from a reader comment;
  weak) [web: attack-daw-swing-p1/p2].
- MuseScore's swing marking defaults to 60 % (3:2) and can be set per score or staff, for eighths or sixteenths
  [code/web: musescore-swing-playback].
- Impro-Visor style files carry two swing values: melody swing and comp swing, as the on-beat eighth's share of
  the beat (0.5 straight, 0.67 triplet, "0.55 to mean just a very slight swing"); swing only reinterprets eighth
  durations [code/web: improvisor-style-editor-tutorial].
- MMA's `SwingMode` (Python, GPL-2+): `Skew=nn` is the on-beat eighth as a percent of a quarter (preset 66 but
  off by default), `Accent=nn,nn` velocity multipliers for on and off beat, `Delay=nn,nn` tick offsets (−20..20),
  `Notes=8|16`. Off-beat onset = on-beat + skewed length + delay. Solo notes are swung only when an on-beat eighth
  is followed by a note exactly one straight eighth later [code: MMA 21.09 `MMA/swing.py`, read via WebFetch; the
  saved copy `mma-swing-py` is Debian's bot-check page, not the file].

### Ballad feel at 55–80 bpm

- Drummer ratios rise toward 3:1 or more at slow tempos [web: friberg-asa-137]. One slow excerpt (DeJohnette,
  72 bpm) had a second-note duration of 416 ms, i.e. close to even eighths at that tempo [web: friberg-asa-137].
- A 12/8 feel is more common at slower tempos [paper: benadon-2006-slicing-the-beat]; 12/8 is used for ballads
  [web: wiki-swing-performance].
- In rock songs, 16th-level syncopation drops sharply above 120 bpm and pervasive 8th syncopation is more
  common at slow tempos [paper: tan-lustig-temperley-2019-anticipatory-syncopation].
- I found no corpus number for "swung 16ths / double-time" in jazz ballads. Practical reading [inference]:
  below about 80 bpm, either straight eighths with swung sixteenths, or a 12/8 (triplet) feel; do not swing the
  eighths at 2:1 in a ballad, because at 60 bpm a 2:1 eighth pair is 667/333 ms, which sounds like a shuffle.
  Our meters already include 12/8.

### Laying back

- Soloists delay downbeats and keep offbeats synchronized with the rhythm section; delays of about 30 ms (85 of
  960 ticks, about 9 % of a quarter) at about 150 bpm; the delay shrinks as tempo rises. A listening experiment
  showed these delays enhance perceived swing. This is distinct from the larger, audible "laid-back" style
  [paper: nelias-2022-html].
- Because the soloist's offbeats stay in sync, delayed downbeats also make the soloist's swing ratio smaller than
  the rhythm section's [paper: nelias-2022-html; web: kth-ensemble-swing].
- Benadon notes soloists raise their BUR at phrase endings, syncing with the rhythm section [paper:
  benadon-2006-slicing-the-beat].

## Pushes and lyric setting

- **Definition used by the corpus work.** A syncopation is a stressed syllable on a weak position with no
  syllable on or before the following stronger beat. Anticipatory syncopation is the case where the syllable
  sits just before a strong beat and is heard as belonging on it; shifting it right by one eighth puts it on the
  beat (and often makes it a chord tone of the next chord) [paper: tan-lustig-temperley-2019-anticipatory-syncopation].
- **Numbers (rock, not jazz).** In the Rolling Stone corpus with stress annotation, 2,382 of 10,433 stressed
  syllables are syncopated at the eighth level (SQ = 0.228). 77.2 % of those sit on eighth positions 4 and 8, just
  before beats 3 and 1 (ASQ = 0.772; 66 of 76 songs above 0.5). At the 16th level SQ = 0.105 and ASQ = 0.740.
  The 19th-century English song corpus has 0 syncopations in 602 stressed syllables. In the rock corpus 43.5 % of
  syllables carry primary stress [paper: tan-lustig-temperley-2019-anticipatory-syncopation].
- **History.** "Fourth-position" syncopation (accent on the 4th quarter of a half-note unit, i.e. just before a
  strong beat) "tends to have an anticipatory character", is absent from published 19th-century vocal music,
  and first appears in notation in ragtime songs and piano music at the end of the 19th century, earlier in
  recordings by African-American singers [paper: temperley-origins-syncopation (abstract)]. So the swing-era
  repertoire electro-swing samples from already uses it [inference].
- Liberman argues the "belongs on the next beat" account is right but not complete for some American popular
  music [web: languagelog-liberman-syncopation].
- **Jazz standards and the Weimar Jazz Database.** The WJazzD holds instrumental solo transcriptions, not sung
  melodies with lyrics [web: jazzomat-glossary]. Bunks et al. (2025) define an "anticipation note" in bebop solos
  as a non-chord tone of the current chord played just before a chord change [paper: bunks-2025-harmonic-tags].
  A ragtime-vs-jazz melody corpus (Odekerken, Volk & Koops 2017) exists but its PDF returned HTTP 500. **I found
  no published share of pushed stressed syllables in sung jazz standards.** If we need one, compute it from a
  lyric-annotated lead-sheet corpus with the SQ/ASQ definitions above [inference].
- **What counts as "on the beat" for prosody when a syllable is pushed** [inference from the TLT definition]:
  a stressed syllable whose onset is one eighth (or one sixteenth) before a beat of weight ≥ 0.5, with no new
  syllable starting on that beat (it is held or followed by a rest through the beat), takes the weight of that
  beat. Otherwise stressed syllables still go on beats: rock still has 77 % of stressed syllables unsyncopated.

## Metric accent: backbeat

- Jazz backbeat: accent on 2 and 4, played on the closed hi-hat, with swing eighths on the ride. "Beat 1 is still
  important in jazz, though—that's still usually where chord changes occur and roots of chords are sounded. It just
  may not be the loudest beat" [web: omt-swing-rhythms].
- Stride piano left hand: single bass note (or octave, 7th or 10th) on beats 1 and 3, chord on 2 and 4 [web:
  wiki-stride]. Traditional comping plays a chord on every beat [web: wiki-comping-jazz].
- Four-on-the-floor was common in jazz drumming until bebop, played lightly ("feathered") [web:
  wiki-four-on-the-floor]. Electro-swing restores it as a loud house kick [web: ni-electro-swing-blog].
- Walking bass tutorials put chord tones (root, 5th, 3rd, 7th) on beats 1 and 3 and passing tones on 2 and 4
  [web: yamaha-no-bass-player-2].
- Consequence [inference]: the melody's metric hierarchy stays as in common practice (1 strongest, 3 next); the
  backbeat is an accompaniment layer. Our `metric_weight` / `weight()` need no change for jazz.

## Jazz harmony as rules

### Functions and cadences

- ii7–V7–Imaj7 in major and iiø7–V7–i(m7) in minor are the core progression, recognised by root motion in fifths
  plus quality (m7–7–maj7 or ø7–7–m7); it is found reliably at final cadences and as a building block throughout
  [web: omt-ii-v-i-lt].
- Applied (secondary) ii–Vs tonicize other chords; a ii–V need not resolve to its I to be heard as one. Example:
  the A section of "Afternoon in Paris" begins with ii–Vs into bVII and bVI, i.e. not on I [web: omt-ii-v-i-lt].
- Any chord can be preceded by its applied V7, and any dominant by its ii (applied ii) [web: omt-embellishing-lt].
- Tritone substitution: any dominant seventh can be replaced by the dominant seventh a tritone away (they share
  the tritone); recognisable by chromatic resolution down a half step (bII7–I) [web: omt-substitutions-lt;
  wiki-tritone-sub]. Over bII7 → Imaj7 the 9, #11 and 13 are available [web: wiki-tritone-sub].
- Backdoor progression: iv7–bVII7–I, the "backdoor ii–V" [web: wiki-backdoor].
- Mode mixture in jazz: most common are iiø7 for ii7 in major and b9 on V7 [web: omt-substitutions-lt].
- Common-tone diminished seventh (CTo7): keeps the root of the chord it embellishes, other voices move by step;
  can be inserted in the middle of a chord's span or before it [web: omt-embellishing-lt].
- Turnarounds: I–vi–ii–V (or iii–vi–ii–V); in rhythm changes the A section repeats I–vi–ii–V, the bridge runs
  III7–VI7–II7–V7 [web: wiki-rhythm-changes; wiki-turnaround]. Chains of applied V7s are a common turnaround
  variant (I–VI7–II7–V7) [web: omt-substitutions-lt].
- Song endings: cadences such as "Misty" and "My Funny Valentine" end ii–V–I with I6 instead of Imaj7 [web:
  omt-ii-v-i-lt]. Bebop and later treat dominant chords as stable; some tunes use a dominant as tonic [web:
  wiki-jazz-chord].

### Chord tones, extensions, avoid notes

- A Dm13 and D dorian have the same pitches; chord-scale pairs for ii–V–I are dorian, mixolydian, ionian;
  melodies imply harmony by putting chord tones on downbeats [web: omt-chord-scale-lt].
- Avoid note: a pitch a semitone above a chord tone, classically the natural 11 (F) over a C major chord; treat
  it as a passing tone. 11ths are often raised to #11 over major chords. The 6th of dorian can be an avoid tone
  because it implies a dominant [web: wiki-avoid-note].
- Comping voices G7 with 3, 13, b7, 9 (B, E, F, A); root and fifth are usually omitted (the bass has the root);
  the fifth stays when altered [web: wiki-comping-jazz]. Extensions go in the upper voices; a 13th voiced below
  the 7th sounds like a 6th; the 5th can almost always be omitted [web: omt-jazz-voicings-lt].
- Swing-era and gypsy-jazz colour: major 6, 6/9, minor 6 (often in place of m7), dominant 7 and 13; the minor 6
  shape doubles as a rootless dominant 7 [web: premierguitar-gypsy-jazz-style; wiki-jazz-chord].

### Voice leading

- Guide tones: the 3–7 paradigm: in fifth-motion progressions the 3rd of one chord leads to the 7th of the next
  and the 7th to the 3rd; a parallel line goes 9th → 13th [web: omt-jazz-voicings-lt; wiki-guide-tone].
- In ii–V–I in C: the 7th of Dm7 (C) falls to the 3rd of G7 (B); the 7th of G7 (F) falls to the 3rd of Cmaj7
  (E); the 3rd of G7 (B), the leading tone, stays as the 7th of Cmaj7 [inference from the 3–7 paradigm]. So
  the seventh still falls, but the leading tone does not have to rise.

### Forms and phrases

- 32-bar AABA: four 8-bar sections; B contrasts in harmony or feel; A's melody is kept, with variation mostly in
  the last A. Songs from musicals often start with a 16-bar sectional verse in free, speech-like rhythm [web:
  wiki-32-bar-form].
- ABAC is the other common 32-bar standard form [inference; the saved page names AABA only].
- 12-bar blues is the other core jazz form [web: omt-blues-harmony-lt].

## Accompaniment

- **Comping rhythm.** The "Charleston" rhythm (hit on 1 and on the "and" of 2) is the simple standard comping
  figure; traditional comping plays every beat, modern comping is sparser [web: wiki-comping-jazz].
  Impro-Visor's example style uses chord patterns `X2 R8 X8 R4` (half, then an offbeat stab), `X2`, `X4`, chosen
  by weight [web: improvisor-style-editor-tutorial].
- **Rootless voicings.** 3, 7, 9, 13 on dominants (above); root left to the bass [web: wiki-comping-jazz;
  keller-rootless; mt21c-jazz-voicings].
- **Walking bass.** Unsyncopated quarter notes ("four feel") mixing scale tones, arpeggios and chromatic passing
  tones [web: wiki-walking-bass]. Construction: root on beat 1, chord or scale tones on 2 and 3, chromatic tone
  on 4 leading to the next root; or root then three chromatic passing tones in fourth/fifth root motion [web:
  bassmag-back-to-roots]. Priority root, 5th, 3rd, 7th; chord tones on 1 and 3; approach the new root by half
  step (often from below) or whole step [web: yamaha-no-bass-player-2]. Impro-Visor's bass vocabulary: B (bass
  note), C (random chord tone), S (scale tone), A (chromatic approach to next bass note), = (repeat), (X e d)
  explicit degree [code/web: improvisor-style-editor-tutorial].
- **Pushed chord changes.** Chord stabs anticipating the next bar by an eighth are standard practice in swing
  arranging and match the anticipatory syncopation above [inference; no saved source states it].
- **Ballad accompaniment.** Two-feel bass (half notes on 1 and 3) and arpeggiated or sustained piano
  [inference; not found in a saved source]. Our existing nocturne-style accompaniment (`accomp.py`) is close to
  a ballad texture already.

## Electro-swing

### What it is

- Dance music combining vintage or modern swing and jazz with house and hip hop; groups often include singers,
  horn players and at least one DJ [web: wiki-electro-swing]. Parov Stelar is described as a pioneer; his style
  blends electronic music with jazz, swing and blues, with "modern beats, vintage sounds, and distinctive brass
  sections" [web: wiki-parov-stelar]. Academic treatment: Inglis, *Electro Swing* (Routledge 2023) [web:
  inglis-2023-book-page; book not read].
- Two forms: a 1920s/30s swing record remixed over house, or an original swing track produced with electronic
  elements [web: electroswingthing-top10-tips]. It is "predominantly sample-based" [web: loopcloud-electro-swing].

### Tempo and groove

- Tempo: "somewhere around 130 BPM" (house) [web: ni-electro-swing-blog]; a commercial sample pack built at 124 bpm
  [web: loopcloud-electro-swing]; Parov Stelar in one catalog: 9 tracks, 87–128 bpm, median 120, most in
  120–125 (individual tracks 113, 115, 120, 125, 125, 128; one downtempo at 95) [web: mixgraph-parov-stelar;
  audiokeychain-all-night; audiokeychain-booty-swing].
- Drums: four-on-the-floor kick, snare (or clap) on 2 and 4, hi-hats on the half beats, varied velocities, some
  notes nudged off the grid [web: ni-electro-swing-blog].
- Swing amount: "Percussion hits set at 16-note swing can instantly transform your house beat"; nudge hats out
  of time or add a clap that "sits lazily over a kick" [web: electroswingthing-top10-tips]. Swing house generally:
  combine swung parts with a fully quantized 4/4 kick and off hat; 16th swing presets around 55 [web:
  attack-jack-swing]. Search summaries also cite 55–65 % at 130–135 bpm [web, search summary only].
- So in the genre the hats and percussion swing at about 55–62 % on 16ths (ratio 1.2–1.6), the kick stays
  straight, and the sampled swing-era horns, piano and vocals carry their own (heavier) eighth swing from the
  source recordings [inference from the above and the Friberg drummer data].
- Syncopation: "plenty of offbeat action"; loop a short vocal note on the offbeat; syncopated organ or synth
  chords [web: electroswingthing-top10-tips].

### Harmony

- Keys: 8 of 9 Parov Stelar tracks in one catalog are minor (89 %) [web: mixgraph-parov-stelar]. Small sample;
  treat "minor by default" as a lean, not a rule.
- Source idiom (swing era and gypsy jazz): minor 6 chords in place of m7, dominant 7, 13, 6/9 [web:
  premierguitar-gypsy-jazz-style]; the gypsy-jazz standard "Minor Swing" is a short repeating 16-bar minor
  progression on i, iv, V7 (Am, Dm, E7) [web: wiki-minor-swing]; rhythm-changes turnarounds I–vi–ii–V [web:
  wiki-rhythm-changes]; CTo7 and diminished passing chords [web: omt-embellishing-lt].
- Production: loops of 2–4 chords repeated for 8–32 bars; producers are warned not to just loop 32 bars and stop
  but to build by adding and removing layers [web: electroswingthing-top10-tips; loopcloud-electro-swing].
- I found no source that counts ii–V or extension use in electro-swing. Reading of the sources [inference]: the
  harmony is swing-era (triads with 6ths, dominant 7ths, minor 6, diminished passing chords, ragtime-style
  V7/V and VI7 chains), not bebop (few ii–V chains, few 9/11/13 colours beyond 6 and 6/9).

### Form

- Arranged like a dance track: a breakdown followed by a drop; reverb up in the breakdown, dry at the drop [web:
  electroswingthing-top10-tips]. Many tracks are repetitive and "you don't have to necessarily aim for some big,
  grandiose 'drop'" [web: ni-electro-swing-blog].
- A sample-based mini-arrangement: intro from the first beats of the A loop with a filter opening; stripped beat
  before the drop; turntable-stop effects into new sections; an A and a B section; outro with beats and bass
  only [web: loopcloud-electro-swing].
- EDM sections are built in groups of 4, 8, 16 or 32 bars; changes every 8 or 16 bars feel natural; DJ intros
  are often about 16 bars [web: samplefocus-edm-structure].
- Contrast with standards [inference]: the unit is the 8-bar loop and the hook, not the AABA chorus; an AABA
  32-bar song can sit inside the dance frame (intro 8–16 bars, verse/hook as A and B, breakdown, drop = hook).

### Vocals and arrangement

- Vocals: jazzy sung vocals, swing-era samples, short vocal notes looped on the offbeat, spoken 1920s-style
  phrases as samples [web: ni-electro-swing-blog; electroswingthing-top10-tips]. Scat singing is the swing-era
  wordless idiom [web: wiki-scat]. I found no source quantifying pushes or scat in electro-swing vocals.
- Instruments: brass (trumpet, trombone, clarinet, sax) [web: wiki-electro-swing]; filtered horn stabs and
  ragtime piano riffs; upright piano; occasional strummed acoustic guitar [web: ni-electro-swing-blog]; double
  bass loops in sample packs [web: loopcloud-electro-swing].
- Bass: either the sampled upright/walking bass or a synth bass; filter the sample's lows to make room for a synth
  bass, which can span an octave and be melodic [web: electroswingthing-top10-tips].
- Sidechain: synth bass and samples ducked by the kick (house "pumping") [web: ni-electro-swing-blog;
  electroswingthing-top10-tips].
- Vintage colour: vinyl/phonograph noise on instruments [web: ni-electro-swing-blog]; pre-1939 recordings are
  often tuned about A = 435 Hz, so samples need retuning (rule of thumb) [web: electroswingthing-top10-tips].

### What the guide must carry vs what ACE-Step can add

- Guide (our score and render) [inference]:
  - the sung melody: pitches, syllable onsets including pushes (one eighth = 242 ms at 124 bpm, longer than
    ACE's 200 ms code frame, so they should survive), phrase lengths and rests;
  - a light vocal swing (eighth ratio about 1.4); whether it survives cover mode is unknown (the shift is
    about 48 ms at ratio 1.5 and 124 bpm);
  - the chord track and the section plan (intro, verse, hook, breakdown, drop) in bars;
  - a simple four-on-the-floor + 2/4 clap + bass + offbeat chord stab accompaniment, so ACE hears the tempo,
    the harmony and where sections change.
- ACE caption (tags) [inference]: "electro swing, swing house, brass section, horn stabs, upright piano, vinyl
  crackle, four on the floor, sidechain, 1920s, female/male jazz vocal". Sidechain pumping, vinyl texture,
  brass timbre and hat swing are sound design ACE can supply; it cannot be relied on for exact form or
  melody.
- The backlog note "ACE swings when the caption asks, but in cover mode it follows the guide's timing" should be
  tested: render one guide straight and one swung at 1.5 and measure onset ratios in ACE's output [inference].

## Computational precedents and code

- **Impro-Visor** (Keller, Harvey Mudd): Java, GPL-2.0, 167 GitHub stars, last push 2023-12-30 (dormant)
  [code: gh-impro-visor; gh api]. A style = bass range, chord range, melody swing, comp swing, voicing type
  (open, closed, quartal, shout), plus weighted bass, chord and drum patterns of lengths 4, 2, 1 beats; a pattern
  is drawn per chord strike with probability weight/sum; the style does not fix meter or instruments [web:
  improvisor-style-editor-tutorial]. Best model for our `accomp.py` style data; not worth embedding.
- **MMA (Musical MIDI Accompaniment)**: Python, GPL, active (current version 25.05.3) [code: mellowood-mma;
  mellowood-mma-downloads]. Groove library includes swing, jazz and walking-bass grooves, described by its own
  author as uneven in quality [web: bandinmusescore-mma-styles]. Its `swing.py` is the cleanest swing-timing
  reference (see above). GPL: copy ideas, not code, unless we accept GPL for that module [inference].
- **Band-in-a-Box**: commercial; styles are weighted patterns and sub-patterns, as in Impro-Visor [web:
  sos-band-in-a-box]. Not usable.
- **MuseScore**: swing playback setting (default 60 %) [web: musescore-swing-playback]. music21: I did not find a
  swing playback feature in what I read [code: music21-midi-translate-docs; not verified further].
- **Walking-bass generators on GitHub**: Pomax/walking-bass (5 stars, no licence, 2023), MaxHilsdorf (1 star, no
  licence, 2019) and others with 0–1 stars [code: gh search]. Too small; write our own from the rules above.
- **Lyric-to-melody systems**: none found that models swing or jazz pushes; nearest are lyric-to-rhythm models for
  Chinese pop (arXiv 2301.01361), ROC (2208.05697) and melody-to-lyric LYRA (ACL 2023) [web: search results only,
  papers not read].

## Rules for our jazz profile

Two profiles: `electro_swing` first (the user's target), `jazz_standard` second. "New field" means the `Style`
dataclass in `scripts/music_spec/staged.py` needs it; "render" means `scripts/music_symbolic`; "accomp" means
`scripts/music_symbolic/accomp.py`.

### Shared by both jazz profiles

| Rule | Number | Source | Where it goes |
|---|---|---|---|
| Pushed stressed syllable counts as on the next beat | onset exactly 1 eighth (or 1 sixteenth) before a position of weight ≥ 0.5; no syllable onset on that position; takes that position's weight | TLT 2019 definitions; Temperley 2021 | new field `push_window` (eighths: 1.0 and 0.5); `validate_rhythm` stressed-on-beat test and the downbeat test use the effective position; `score_spec.py` stops counting it as syncopation |
| Share of stressed syllables still on beats, pushes counted as on | keep `stress_on_beat` = 0.8 | rock: 77 % unsyncopated at the eighth level | existing field |
| Cap on pushes | `max_push_share` 0.3 of stressed syllables | rock SQ 0.228 (ceiling with margin) [inference] | new field, checked in `validate_rhythm` |
| Pushes go before strong beats | ≥ 0.7 of pushes before beats 1 or 3 | rock ASQ 0.772 | new check (warning) |
| Unstressed syllable on a downbeat | unchanged; a pushed stressed syllable held over the downbeat satisfies it | TLT | `validate_rhythm` |
| Melodic metric weights | unchanged (1 > 3 > 2 = 4) | OMT swing chapter (beat 1 carries chord changes) | none; `weight()` stays |
| Backbeat | accents on 2 and 4 in drums/comping only | OMT swing chapter; NI | accomp + new drum track |
| Roles | add 1 → D (bII7 tritone sub), 10 → D (bVII7 backdoor); keep 2, 5 → PD; 9, 4 → TS | OMT substitutions; wiki-backdoor | `roles` (but quality matters, see next) |
| Role needs quality | V and bII as D only if dominant quality; ii as PD only as m7 or ø7 | OMT ii–V–I | fixes known gap L1 for jazz; `chord_roles` |
| Stable tonic forms | I, I6, I6/9, Imaj7, Imaj9; in minor i, im6, im7 (not im(maj7) for the final) | OMT ii–V–I (I6 endings); gypsy-jazz minor 6 | final-chord check in `validate_harmony` |
| Chord tones by quality | maj: +9, 6/13, #11; dom: +9, 13, (#11, b9, #9, b13 only if written); m7: +9, 11; m6: +9; ø7: +11, b13 | OMT chord-scale; wiki-avoid-note | replace single `stable_extensions` with a per-quality table |
| Avoid notes | natural 11 over maj and dom as a held note; b9 over maj/min | wiki-avoid-note | surface check: avoid note only as passing tone, never on a beat of weight ≥ 0.5 held > 1 eighth |
| Leading tone | free (may stay as 7th of Imaj7) | 3–7 voice leading | `leading_tone_rises = False` |
| Seventh of dominant | falls by step (to 3rd of next chord) | 3–7 voice leading | `seventh_falls = True`; extend to 9/13/sus dominants (known gap L6) |
| Swing render | eighth ratio and level per part (vocal, comp, drums) | Friberg; Nelias; Linn | new fields `swing` dict; applied at render (MIDI timing), spec durations stay straight |

### `electro_swing` (first target)

| Rule | Number | Source | Where it goes |
|---|---|---|---|
| Meter | 4/4 only | NI, Attack | plan check |
| Tempo | 115–130 bpm, default 122 | Mixgraph (median 120), NI (~130), Loopcloud (124) | plan bpm window per style (today constant 50–140) |
| Vocal swing | eighths, ratio 1.4 (58 %), range 1.25–1.5 | Nelias (soloists < 1.5); Benadon low/high BUR | render |
| Hat/percussion swing | 16ths, 57 % (ratio 1.33), range 54–62 % | EST tip 1; Attack (55); Linn (54, 62) | render, drum track |
| Kick | straight four-on-the-floor | NI; Attack | drum track |
| Clap/snare | beats 2 and 4, may sit up to ~10 ms late | NI; EST tip 1 ("lazily") | drum track |
| Vocal downbeat delay | 0 ms in the guide (below ACE's resolution); optional 10–20 ms for a symbolic-only render | Nelias (30 ms at 150 bpm for jazz soloists) [inference for the genre] | render option |
| Key | minor preferred (warn if major? no: allow both) | Mixgraph 89 % minor (n = 9) | brief, not a check |
| Chord vocabulary | i, im6, im7, iv(m6), V7, V7b9, bVI7, VI7, I6, I6/9, dim7 passing, V7/V | Minor Swing; Premier Guitar; OMT embellishing | brief + chord-symbol reader (already reads these) |
| Loop length | 2–4 chords, loop of 2, 4 or 8 bars, repeated | EST tips; Loopcloud | plan: allow lines in a group to repeat chords exactly (already) |
| Cadences | final: V7–i (or V7–I6); open: line ending on V7 (HC); loop return (i after V7 next line) counts | Minor Swing shape [inference] | `cadences`, `final`, `open_` |
| "Start on I" | keep for this profile (vamps start on i) | Minor Swing | the constant becomes a profile field `start_on_tonic=True` |
| Section lengths | multiples of 8 bars; intro 8–16 bars instrumental; breakdown 8–16 bars; drop = hook | samplefocus; EST; Loopcloud | plan check: section bars % 8 == 0 |
| Hook | the hook line group repeats unchanged at least 2× per song | EST tip 6 (repetition, then vary layers) [inference] | plan check |
| Pushes | `push_window` 1.0 and 0.5; `max_push_share` 0.3 | shared rules | rhythm |
| Accompaniment for the guide | kick every beat; clap 2 & 4; offbeat chord stab (piano/brass) on "and" of 2 and 4 or Charleston; bass: root–5th pattern or walking (root on 1, approach on 4) | NI; wiki-comping-jazz; bassmag | accomp: new `electro_swing` texture alongside the nocturne |
| Left to ACE caption | brass section, horn stabs, vinyl crackle, sidechain pumping, swing house, 1920s | NI; EST | caption template |

### `jazz_standard` (second)

| Rule | Number | Source | Where it goes |
|---|---|---|---|
| Tempo and swing | 100–200 bpm: vocal ratio 1.3–1.5, comp 1.6–2.0, ride 2.0–2.5 falling to ~1.3 above 250 bpm | Friberg (drummer > 2 at medium tempo, → 1 at fast); Nelias | render |
| Ballad (55–80 bpm) | straight eighths + swung 16ths (55–60 %), or 12/8; no 2:1 eighths | Benadon (12/8 at slow tempos); TLT; [inference] | plan meter choice + render |
| Laying back | vocal downbeats 20–30 ms late, offbeats on time (symbolic render only) | Nelias; Friberg | render |
| Form | AABA 32 bars (8-bar sections) or ABAC; optional 16-bar verse | wiki-32-bar-form | plan check |
| Start | may start on ii (or an applied ii–V) | OMT ("Afternoon in Paris") | profile field `start_on_tonic=False` |
| Cadences | PAC = ii–V–I (or bII7–I, or iv7–bVII7–I backdoor) at section end; HC = ends on V7 or ii–V; turnaround I–vi–ii–V ending a section counts as open | OMT ii–V–I, substitutions; wiki-backdoor; wiki-rhythm-changes | `cadences`, `open_`, `closing` |
| Secondary ii–Vs | allowed anywhere; a ii–V need not resolve | OMT ii–V–I | `chord_roles` treats a m7→7 fifth pair as a local PD–D |
| Comping | Charleston (1, and-of-2) weighted ~50 %, half notes ~25 %, quarters ~25 % | wiki-comping-jazz; Impro-Visor weights | accomp |
| Voicings | rootless 3-7-9-13 (dominant), 3-7-9-5 or 3-6-9 (major), placed by voice leading | wiki-comping-jazz; OMT voicings | accomp (already prefers guide tones) |
| Walking bass | quarter notes; beat 1 root (or bass note); beats 2–3 chord or scale tones; beat 4 chromatic approach (±1 semitone) or scale step to the next root | bassmag; yamaha; Impro-Visor `A` | accomp: new `walking` bass mode |
| Ballad bass | half notes on 1 and 3 (two-feel) | [inference] | accomp |

### Constants that must move into the profile (M8)

The research does not change the M8 list; it adds numbers for a few of them [inference]: `start_on_tonic`
(True for electro-swing, False for standards), the plan bpm window (115–130 / 55–240), section length multiple
(8), and the per-quality extension table replacing `stable_extensions`. Step sizes, gap-fill, held line end and
the `similar_lines` thresholds have no jazz-specific numbers in the literature I read; keep the common-practice
values.

## Gaps

- No corpus share of pushed stressed syllables in sung jazz standards or electro-swing vocals.
- No count of ii–V or extension use in electro-swing; the harmony description is built from its swing-era
  sources and tutorials.
- Electro-swing tempo/key data is one small catalog (9 tracks) plus tutorials.
- Whether swing in a cover guide survives ACE's 5 Hz codes is untested.
- Pushed chord changes in comping and the ballad two-feel are standard practice but not sourced here.

## Files

Archive `docs/research/sources/2026-12-21-jazz-style/`: `progress.md`, `report.md`, `fetch-log.jsonl`, `cards/`,
`raw/` and `text/` (the last two git-ignored by `docs/research/sources/.gitignore`). Failed or unusable fetches
(logged): corcoran-frieler-2021-record (403), masterclass-electro-swing (403), npr-2013-electro-swing (403),
ni-electro-swing (404, the blog copy saved instead), beatport pages (403), all viva.pressbooks Open Music Theory
pages (403, LibreTexts copies saved), thejazzpianosite pages (403), odekerken-volk-koops-2017 (500), core-77038427
(403), mt21c-jazz-intro (404); dittmar-2015-ride-swing-ismir saved an HTML page, not the paper; mma-ref-node1 and
mma-swing-py saved Debian's bot-check page (swing.py was read via WebFetch).
