// Headless OpenUtau runner (symbolic spike 2026-12-20; production copy for scripts/music_symbolic, adds --g2p-words).
//
// Usage:
//   OuHeadless --in FILE.(musicxml|mid|ustx) --out-dir DIR --name NAME
//              [--tempo-from FILE.mid]     replace the imported tempo map with the one in this MIDI file
//              [--tuning NOTE_INDEX:CENTS] set UNote.tuning on one note (the microtone route)
//              [--singer "CHiAKi v1.8.1"] [--phonemizer OpenUtau.Core.DiffSinger.DiffSingerRussianPhonemizer]
//              [--no-render]
//              [--edits FILE.json]         {"curves": {"tenc": 20, "velc": 80, ...}  constant curve value over every voice part,
//                                           "note_exp": {"clr": 4}  per-note expression on every phoneme (voice colour index),
//                                           "offsets": [{"note": I, "index": K, "offset": TICKS}]  phoneme position overrides,
//                                           "load_rendered_pitch": true  run the voicebank's pitch model on every voice
//                                                                        part before rendering (OpenUtau's "Load rendered
//                                                                        pitch"; expressiveness from the "pexp" curve);
//                                                                        NAME.ustx is then saved again with the PITD curve,
//                                           "pitch_vowels": ["ru/x", "ru/y"]  with load_rendered_pitch: symbols the pitch
//                                                                        model's dictionary must treat as vowels (Awata's
//                                                                        dspitch/dsdict.yaml types these two as consonants,
//                                                                        so notes sung on them became rest notes)}
// Writes DIR/NAME.import.json (notes + tempos exactly as OpenUtau's importer produced them),
// DIR/NAME.ustx, DIR/NAME.phonemes.json (phonemizer output per note) and DIR/NAME.wav (unless --no-render).
// Uses OpenUtau's own importers, phonemizer and render path; no weights are touched directly.
// Data/cache dirs come from XDG_DATA_HOME / XDG_CACHE_HOME (set them to keep everything out of ~).
using System.Collections.Concurrent;
using System.Text.Json;
using OpenUtau.Core;
using OpenUtau.Classic;
using OpenUtau.Core.Doc;
using OpenUtau.Core.Format;
using OpenUtau.Core.Ustx;
using OpenUtau.Core.Util;
using Serilog;

class ErrSub : ICmdSubscriber {
    public readonly List<string> Errors = new();
    public void OnNext(UCommand cmd, bool isUndo) {
        if (cmd is ErrorMessageNotification e) {
            var msg = $"{e.message} {e.e}";
            Errors.Add(msg);
            Console.Error.WriteLine("[openutau error] " + msg);
        }
    }
}

static class Program {
    static readonly BlockingCollection<Action> ui = new();

    static void Pump(Func<bool> done, double timeoutS, string what) {
        var t0 = DateTime.UtcNow;
        while (!done()) {
            if (ui.TryTake(out var a, 50)) a();
            if ((DateTime.UtcNow - t0).TotalSeconds > timeoutS) throw new TimeoutException("waiting for " + what);
        }
        while (ui.TryTake(out var b)) b();
    }

    static string Arg(string[] args, string name, string? dflt = null) {
        int i = Array.IndexOf(args, name);
        if (i >= 0 && i + 1 < args.Length) return args[i + 1];
        if (dflt != null) return dflt;
        throw new ArgumentException("missing " + name);
    }

    // --g2p-words FILE --lang ru|en --g2p-out FILE.json: raw base-G2P output (zero_ru / ARPAbet symbols, stress
    // kept) for each word, one word per line. Used by scripts/music_symbolic/stress.py to compare the G2P's stress
    // with the lyric file's '+' marks. No singer is loaded.
    static int DumpG2p(string[] args) {
        string lang = Arg(args, "--lang");
        OpenUtau.Api.IG2p g2p = lang == "ru" ? new OpenUtau.Core.G2p.RussianG2p() : new OpenUtau.Core.G2p.ArpabetG2p();
        var words = File.ReadAllLines(Arg(args, "--g2p-words")).Select(w => w.Trim()).Where(w => w.Length > 0).Distinct();
        var res = new Dictionary<string, object>();
        foreach (var w in words) {
            var ph = g2p.Query(w) ?? g2p.Query(w.ToLowerInvariant()) ?? Array.Empty<string>();
            res[w] = new { phonemes = ph, vowels = ph.Select(p => g2p.IsVowel(p)).ToArray() };
        }
        File.WriteAllText(Arg(args, "--g2p-out"), JsonSerializer.Serialize(res,
            new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
        return 0;
    }

    // Curve defaults for the DiffSinger curves the harness may set (USTx.cs / DiffSingerRenderer.cs).
    static readonly Dictionary<string, (float min, float max, float dflt)> CurveRanges = new() {
        ["tenc"] = (-100, 100, 0), ["brec"] = (-100, 100, 0), ["genc"] = (-100, 100, 0), ["voic"] = (0, 100, 100),
        ["velc"] = (0, 200, 100), ["ene"] = (-100, 100, 0), ["pexp"] = (0, 100, 100), ["dyn"] = (-240, 120, 0),
    };

    static void ApplyEdits(UProject project, List<UVoicePart> parts, string path) {
        using var js = JsonDocument.Parse(File.ReadAllText(path));
        var root = js.RootElement;
        if (root.TryGetProperty("curves", out var curves)) {
            foreach (var c in curves.EnumerateObject()) {
                string abbr = c.Name.ToLowerInvariant();
                int v = (int)Math.Round(c.Value.GetDouble());
                if (!project.expressions.ContainsKey(abbr)) {
                    var r = CurveRanges[abbr];
                    project.RegisterExpression(new UExpressionDescriptor(abbr, abbr, r.min, r.max, r.dflt) { type = UExpressionType.Curve });
                }
                foreach (var part in parts) {
                    part.curves.RemoveAll(x => x.abbr == abbr);
                    var cv = new UCurve(abbr);
                    int end = part.notes.Count > 0 ? part.notes.Max(n => n.End) + 4800 : 4800;
                    for (int x = 0; x <= end; x += 480) { cv.xs.Add(x); cv.ys.Add(v); }
                    part.curves.Add(cv);
                }
                Log.Information($"curve {abbr} = {v} on {parts.Count} part(s)");
            }
        }
        if (root.TryGetProperty("note_exp", out var nexp)) {
            // per-note phoneme expressions on every phoneme slot (clr = voice colour / subbank index, shft ...)
            foreach (var e in nexp.EnumerateObject()) {
                string abbr = e.Name.ToLowerInvariant();
                float v = (float)e.Value.GetDouble();
                foreach (var n in parts.SelectMany(p => p.notes)) {
                    n.phonemeExpressions.RemoveAll(x => x.abbr == abbr);
                    for (int k = 0; k < 16; k++) n.phonemeExpressions.Add(new UExpression(abbr) { index = k, value = v });
                }
                Log.Information($"note expression {abbr} = {v} on every note");
            }
        }
        if (root.TryGetProperty("offsets", out var offs)) {
            // offsets[].note is the "index" of NAME.phonemes.json, which numbers the notes within each voice part;
            // flattening several parts would put them on the wrong notes, so only one part is allowed.
            if (parts.Count != 1 && offs.GetArrayLength() > 0)
                throw new InvalidOperationException($"phoneme offsets need exactly one voice part, the project has {parts.Count}");
            var notes = parts.SelectMany(p => p.notes).ToList();
            int k = 0;
            foreach (var o in offs.EnumerateArray()) {
                var n = notes[o.GetProperty("note").GetInt32()];
                int idx = o.GetProperty("index").GetInt32();
                var ov = n.phonemeOverrides.FirstOrDefault(x => x.index == idx);
                if (ov == null) { ov = new UPhonemeOverride { index = idx }; n.phonemeOverrides.Add(ov); }
                ov.offset = o.GetProperty("offset").GetInt32();
                k++;
            }
            Log.Information($"{k} phoneme offsets set");
        }
    }

    static string[] PitchVowels(string editsPath) {
        using var js = JsonDocument.Parse(File.ReadAllText(editsPath));
        return js.RootElement.TryGetProperty("pitch_vowels", out var v) && v.ValueKind == JsonValueKind.Array
            ? v.EnumerateArray().Select(x => x.GetString()!).ToArray() : Array.Empty<string>();
    }

    // The pitch model decides which notes are rests from its own dictionary's vowel types (DsPitch.LoadG2p reads
    // dspitch/dsdict.yaml; DiffSingerUtils.PaddedNoteTimeline: a note with no vowel is a rest and gets a neighbour's
    // note_midi; the word division uses the same types). Rebuild that dictionary as LoadG2p does, with the given
    // symbols typed as vowels, and put it into the singer's pitch predictor. DiffSingerSinger is internal and
    // DsPitch.g2p private, hence reflection; any mismatch with the OpenUtau source throws instead of passing silently.
    static void RetypePitchVowels(USinger singer, string[] vowels) {
        var getter = singer.GetType().GetMethod("getPitchPredictor")
            ?? throw new Exception($"singer {singer.Name} ({singer.GetType().Name}) has no getPitchPredictor");
        var dsPitch = getter.Invoke(singer, null) ?? throw new Exception($"singer {singer.Name} has no pitch model");
        var field = dsPitch.GetType().GetField("g2p", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new Exception("DsPitch.g2p field not found");
        string dict = Path.Combine(singer.Location, "dspitch", "dsdict.yaml");
        var builder = OpenUtau.Api.G2pDictionary.NewBuilder().Load(File.ReadAllText(dict));
        builder.AddSymbol("SP", true);
        builder.AddSymbol("AP", true);
        var old = (OpenUtau.Api.IG2p)field.GetValue(dsPitch)!;
        foreach (var v in vowels) {
            if (!old.IsValidSymbol(v)) throw new Exception($"pitch_vowels: {v} is not a symbol of {dict}");
            builder.AddSymbol(v, true, false);   // a vowel, and no longer a glide (ru/y was a semivowel)
        }
        var g2p = builder.Build();
        foreach (var v in vowels) {
            if (!g2p.IsVowel(v)) throw new Exception($"pitch_vowels: {v} still not a vowel");
            Log.Information($"pitch model: {v} vowel {old.IsVowel(v)} -> {g2p.IsVowel(v)}");
        }
        field.SetValue(dsPitch, g2p);
    }

    static bool WantsRenderedPitch(string editsPath) {
        using var js = JsonDocument.Parse(File.ReadAllText(editsPath));
        return js.RootElement.TryGetProperty("load_rendered_pitch", out var v) && v.ValueKind == JsonValueKind.True;
    }

    // OpenUtau's "Load rendered pitch" batch edit on every note of every voice part: the pitch model (with the pexp
    // curve as its expressiveness input) predicts f0 per phrase and the edit writes it into PITD, relative to the base
    // pitch. The edit is posted to the UI lane; pump until each part has a non-empty PITD curve and the work graph
    // has rebuilt the render phrases from the edited document.
    static void LoadRenderedPitchAll(OpenUtau.Core.WorkGraph.WorkGraphEngine wg) {
        var doc = DocManager.Inst.ProjectDoc;
        var ids = doc.Parts.OfType<VoicePartDoc>().Select(p => p.Id).ToList();
        foreach (var id in ids) {
            wg.TryGetRenderPhrases(id, out var before);
            var t0 = DateTime.UtcNow;
            new OpenUtau.Core.Editing.LoadRenderedPitch().Run(DocManager.Inst.ProjectDoc, id, Array.Empty<Guid>(), DocManager.Inst);
            Pump(() => DocManager.Inst.ProjectDoc.Parts.OfType<VoicePartDoc>().First(p => p.Id == id)
                          .FindCurve(OpenUtau.Core.Format.Ustx.PITD) is { IsEmpty: false }, 600, "rendered pitch");
            Pump(() => wg.TryGetRenderPhrases(id, out var ph) && ph.Length > 0 && ph != before, 300, "phrases after pitch");
            var curve = DocManager.Inst.ProjectDoc.Parts.OfType<VoicePartDoc>().First(p => p.Id == id).FindCurve(OpenUtau.Core.Format.Ustx.PITD)!;
            Log.Information($"rendered pitch on part {id}: {curve.Xs.Length} PITD points in {(DateTime.UtcNow - t0).TotalSeconds:F1}s");
        }
        Thread.Sleep(500);
        Pump(() => true, 1, "settle");
    }

    static int Main(string[] args) {
        System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance);  // as OpenUtau's Program does
        Log.Logger = new LoggerConfiguration().MinimumLevel.Information().WriteTo.Console(standardErrorFromLevel: Serilog.Events.LogEventLevel.Verbose).CreateLogger();
        if (Array.IndexOf(args, "--g2p-words") >= 0) return DumpG2p(args);
        string inFile = Path.GetFullPath(Arg(args, "--in"));
        string outDir = Path.GetFullPath(Arg(args, "--out-dir"));
        string name = Arg(args, "--name");
        string singerName = Arg(args, "--singer", "CHiAKi v1.8.1");
        string phonemizerType = Arg(args, "--phonemizer", "OpenUtau.Core.DiffSinger.DiffSingerRussianPhonemizer");
        string? tempoFrom = Array.IndexOf(args, "--tempo-from") >= 0 ? Path.GetFullPath(Arg(args, "--tempo-from")) : null;
        string? tuningArg = Array.IndexOf(args, "--tuning") >= 0 ? Arg(args, "--tuning") : null;
        bool render = Array.IndexOf(args, "--no-render") < 0;
        string? editsArg = Array.IndexOf(args, "--edits") >= 0 ? Path.GetFullPath(Arg(args, "--edits")) : null;
        Directory.CreateDirectory(outDir);

        // CPU only: OpenUtau's ONNX runner preference.
        Preferences.Default.OnnxRunner = "CPU";
        Preferences.Default.DiffSingerSteps = 20;          // CHiAKi card: acoustic 20, variance 40, pitch 10
        Preferences.Default.DiffSingerStepsVariance = 40;
        Preferences.Default.DiffSingerStepsPitch = 10;

        var errs = new ErrSub();
        ToolsManager.Inst.Initialize();
        DocManager.Inst.Initialize(Thread.CurrentThread, a => ui.Add(a));
        DocManager.Inst.AddSubscriber(errs);
        SingerManager.Inst.Initialize();
        var singer = SingerManager.Inst.Singers.Values.FirstOrDefault(s => s.Name == singerName)
            ?? throw new Exception($"singer '{singerName}' not found; have: {string.Join(", ", SingerManager.Inst.Singers.Values.Select(s => s.Name))}");
        singer.EnsureLoaded();
        Log.Information($"Singer {singer.Id} / {singer.Name} loaded={singer.Loaded}");

        // 1. Import with OpenUtau's own importer (the thing under test).
        var doc0 = Formats.ReadProject(new[] { inFile }) ?? throw new Exception("import returned null");
        var project = MutableProjectBridge.ToMutable(doc0);
        if (tempoFrom != null) {
            var tp = MidiWriter.LoadProject(tempoFrom);
            project.tempos = tp.tempos;
            Log.Information($"Tempo map replaced from {tempoFrom}: {tp.tempos.Count} changes");
        }
        var voiceParts = project.parts.OfType<UVoicePart>().ToList();
        if (tuningArg != null) {
            var sp = tuningArg.Split(':');
            var n = voiceParts[0].notes.ElementAt(int.Parse(sp[0]));
            n.tuning = int.Parse(sp[1]);
            Log.Information($"note {sp[0]} tone={n.tone} tuning={n.tuning}");
        }
        if (editsArg != null) ApplyEdits(project, voiceParts, editsArg);
        var import = new {
            source = inFile,
            resolution = project.resolution,
            tempos = project.tempos.Select(t => new { t.position, t.bpm }).ToList(),
            time_signatures = project.timeSignatures.Select(t => new { t.barPosition, t.beatPerBar, t.beatUnit }).ToList(),
            parts = voiceParts.Select(p => new {
                p.trackNo, p.position,
                notes = p.notes.Select(n => new { n.position, n.duration, n.tone, n.tuning, n.lyric }).ToList(),
            }).ToList(),
        };
        File.WriteAllText(Path.Combine(outDir, name + ".import.json"), JsonSerializer.Serialize(import, new JsonSerializerOptions { WriteIndented = true }));

        // 2. Singer + phonemizer + renderer on every voice track, save .ustx, open it like the GUI does.
        foreach (var track in project.tracks) {
            track.singer = singer.Id;
            track.phonemizer = phonemizerType;
            track.RendererSettings.renderer = OpenUtau.Core.Render.Renderers.DIFFSINGER;
        }
        string ustx = Path.Combine(outDir, name + ".ustx");
        Ustx.Save(ustx, project);
        Formats.LoadProject(new[] { ustx });
        Pump(() => true, 1, "load");

        // 3. Wait for the phonemizer and phrase building.
        var doc = DocManager.Inst.ProjectDoc;
        var wg = OpenUtau.Core.Execution.AppSession.Current.WorkGraph;
        var vparts = doc.Parts.OfType<VoicePartDoc>().ToList();
        Pump(() => vparts.All(p => wg.TryGetLivePhonemes(p.Id, out var s) && s.Phonemes.Length > 0
                                   && wg.TryGetRenderPhrases(p.Id, out var ph) && ph.Length > 0), 300, "phonemes");
        Thread.Sleep(500);
        Pump(() => true, 1, "settle");
        doc = DocManager.Inst.ProjectDoc;
        var phon = new List<object>();
        foreach (var p in doc.Parts.OfType<VoicePartDoc>()) {
            wg.TryGetLivePhonemes(p.Id, out var snap);
            var byNote = snap!.Phonemes.GroupBy(x => x.NoteId).ToDictionary(g => g.Key, g => g.OrderBy(x => x.PhonemeIndex).ToList());
            int i = 0;
            foreach (var n in p.Notes) {
                byNote.TryGetValue(n.Id, out var ps);
                phon.Add(new {
                    index = i++, tick = p.Position + n.Position, dur_ticks = n.Duration, n.Tone, n.Tuning, n.Lyric,
                    note_ms = doc.TimeAxis.TickPosToMsPos(p.Position + n.Position),
                    note_end_ms = doc.TimeAxis.TickPosToMsPos(p.Position + n.End),
                    phonemes = (ps ?? new()).Select(x => new { x.Phoneme, x.PhonemeIndex, x.PositionMs, x.DurationMs, x.Error }).ToList(),
                });
            }
        }
        File.WriteAllText(Path.Combine(outDir, name + ".phonemes.json"),
            JsonSerializer.Serialize(new { tempos = doc.TimeAxis, notes = phon, errors = errs.Errors },
                new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));

        // 3b. Optional: the voicebank's DiffSinger pitch model writes the PITD curve (off unless the edits ask for it).
        if (editsArg != null && WantsRenderedPitch(editsArg)) {
            var pitchVowels = PitchVowels(editsArg);
            if (pitchVowels.Length > 0) RetypePitchVowels(singer, pitchVowels);
            LoadRenderedPitchAll(wg);
            doc = DocManager.Inst.ProjectDoc;
            Ustx.Save(ustx, MutableProjectBridge.ToMutable(doc));
            Log.Information($"Saved {ustx} with the rendered pitch");
        }

        // 4. Render through OpenUtau's export path.
        if (render) {
            string wav = Path.Combine(outDir, name + ".wav");
            var t0 = DateTime.UtcNow;
            var task = PlaybackManager.Inst.RenderMixdown(doc, wav);
            Pump(() => task.IsCompleted, 1800, "render");
            Log.Information($"Rendered {wav} in {(DateTime.UtcNow - t0).TotalSeconds:F1}s exists={File.Exists(wav)}");
            if (!File.Exists(wav)) return 2;
        }
        return errs.Errors.Count == 0 ? 0 : 3;
    }
}
