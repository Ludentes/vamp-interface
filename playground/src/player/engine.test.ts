import { beforeEach, describe, expect, it } from "vitest";
import { FakeContext } from "../test/fakeAudio";
import { fixtureSong } from "../test/fixture";
import { PlayerEngine } from "./engine";

let ctx: FakeContext;
let engine: PlayerEngine;

beforeEach(() => {
  ctx = new FakeContext();
  engine = new PlayerEngine({
    context: ctx as unknown as AudioContext,
    fetch: ctx.fetch,
    baseUrl: "songs/test/",
  });
});

/** Play, then move the clock so that `q` quarters have sounded (120 bpm: 1 q = 0.5 s). */
function playFor(q: number) {
  engine.play();
  const when = ctx.live[0].started!.when;
  ctx.currentTime = when + q * 0.5;
}

describe("loading", () => {
  it("is idle, then loading, then ready", async () => {
    expect(engine.state.status).toBe("idle");
    const done = engine.load(fixtureSong());
    expect(engine.state.status).toBe("loading");
    await done;
    expect(engine.state).toMatchObject({
      status: "ready",
      positionQ: 0,
      variantId: "original",
      loop: null,
      failed: [],
    });
  });

  it("ignores play and variant switches until loading finishes", async () => {
    const done = engine.load(fixtureSong());
    engine.play();
    engine.setVariant("dominant-iv");
    expect(ctx.sources).toHaveLength(0);
    await done;
    expect(engine.state.variantId).toBe("original");
    expect(engine.state.status).toBe("ready");
  });

  it("tells subscribers about changes", async () => {
    const seen: string[] = [];
    engine.subscribe(() => seen.push(engine.state.status));
    await engine.load(fixtureSong());
    expect(seen).toContain("loading");
    expect(seen.at(-1)).toBe("ready");
  });
});

describe("finished recordings", () => {
  it("play in sync, one at a time, with no voice to look for", async () => {
    const song = fixtureSong();
    song.variants = song.variants.map((v) => ({ ...v, stems: { band: { file: `${v.id}.m4a`, length_s: 8 } } }));
    await engine.load(song);
    expect(engine.state).toMatchObject({ status: "ready", failed: [] });
    engine.play();
    expect(ctx.live).toHaveLength(2);
    expect(new Set(ctx.live.map((s) => s.started!.when)).size).toBe(1);
    engine.setVariant("dominant-iv");
    expect(engine.state.variantId).toBe("dominant-iv");
  });
});

describe("playing", () => {
  beforeEach(() => engine.load(fixtureSong()));

  it("starts every stem on one clock time and offset, the shared band once", () => {
    engine.play();
    expect(ctx.live.map((s) => s.buffer!.url).sort()).toEqual([
      "songs/test/band.m4a",
      "songs/test/voice-dominant-iv.m4a",
      "songs/test/voice-original.m4a",
    ]);
    expect(new Set(ctx.live.map((s) => `${s.started!.when} ${s.started!.offset}`)).size).toBe(1);
    expect(ctx.live[0].started!.when).toBeGreaterThan(ctx.currentTime);
    expect(ctx.state).toBe("running");
    expect(engine.state.status).toBe("playing");
  });

  it("hears only the current variant's voice", () => {
    engine.play();
    expect(ctx.level("band.m4a")).toBe(1);
    expect(ctx.level("voice-original.m4a")).toBe(1);
    expect(ctx.level("voice-dominant-iv.m4a")).toBe(0);
  });

  it("reports the position from the audio clock, so a background tab cannot drift", () => {
    playFor(3);
    expect(engine.state.positionQ).toBeCloseTo(3);
    ctx.currentTime += 1; // no timer or frame has run
    expect(engine.state.positionQ).toBeCloseTo(5);
  });

  it("switches variants without restarting: same position, 30 ms crossfade", () => {
    playFor(5);
    const sources = ctx.sources.length;
    const before = engine.state.positionQ;
    engine.setVariant("dominant-iv");
    expect(engine.state.positionQ).toBe(before);
    expect(engine.state.variantId).toBe("dominant-iv");
    expect(ctx.sources).toHaveLength(sources);
    expect(ctx.level("voice-original.m4a")).toBe(0);
    expect(ctx.level("voice-dominant-iv.m4a")).toBe(1);
    expect(ctx.level("band.m4a")).toBe(1);
    // Two voice fades of 30 ms; the shared band is not faded.
    const fades = ctx.gains.flatMap((g) => g.gain.ramps).filter((r) => Math.abs(r.at - ctx.currentTime - 0.03) < 1e-6);
    expect(fades).toHaveLength(2);
  });

  it("pauses and resumes from the same place", () => {
    playFor(4);
    engine.pause();
    expect(engine.state.status).toBe("ready");
    expect(ctx.live).toHaveLength(0);
    ctx.currentTime += 60;
    expect(engine.state.positionQ).toBeCloseTo(4);
    engine.play();
    expect(ctx.live[0].started!.offset).toBeCloseTo(2);
  });

  it("seeks while playing by restarting all stems together", () => {
    playFor(1);
    engine.seek(10);
    expect(engine.state.positionQ).toBeCloseTo(10);
    expect(ctx.live).toHaveLength(3);
    expect(new Set(ctx.live.map((s) => `${s.started!.when} ${s.started!.offset}`)).size).toBe(1);
    expect(ctx.live[0].started!.offset).toBeCloseTo(5);
  });

  it("seeks while stopped, clamped to the song", () => {
    engine.seek(-3);
    expect(engine.state.positionQ).toBe(0);
    engine.seek(999);
    expect(engine.state.positionQ).toBe(16);
  });

  it("stops at the end and returns to the start", () => {
    playFor(16);
    ctx.live[0].onended!();
    expect(engine.state.status).toBe("ready");
    expect(engine.state.positionQ).toBe(0);
  });

  it("takes the song's length from length_q", async () => {
    await engine.load({ ...fixtureSong(), length_q: 14 });
    engine.seek(999);
    expect(engine.state.positionQ).toBe(14);
  });

  it("sets voice and band volume, and keeps it across a switch", () => {
    engine.play();
    engine.setGain("voice", 0.5);
    engine.setGain("band", 0.25);
    engine.setVariant("dominant-iv");
    expect(ctx.level("voice-dominant-iv.m4a")).toBe(0.5);
    expect(ctx.level("band.m4a")).toBe(0.25);
    engine.setGain("voice", 7);
    expect(ctx.level("voice-dominant-iv.m4a")).toBe(1);
  });
});

describe("loop", () => {
  beforeEach(() => engine.load(fixtureSong()));

  it("loops in the audio nodes and wraps the position", () => {
    engine.setLoop([4, 8]);
    expect(engine.state.positionQ).toBe(4);
    playFor(5); // 4 q to the loop end, 1 q more
    for (const s of ctx.live) {
      expect(s).toMatchObject({ loop: true, loopStart: 2, loopEnd: 4 });
    }
    expect(engine.state.positionQ).toBeCloseTo(5);
    ctx.currentTime += 0.5 * 4 * 10; // ten more rounds
    expect(engine.state.positionQ).toBeCloseTo(5);
  });

  it("set while playing inside the range keeps the position", () => {
    playFor(5);
    engine.setLoop([4, 8]);
    expect(engine.state.positionQ).toBeCloseTo(5.1); // where the new sources take over, 50 ms on
    expect(ctx.live.every((s) => s.loop)).toBe(true);
  });

  it("stays inside the loop on seek and on switch", () => {
    engine.setLoop([4, 8]);
    playFor(2);
    engine.seek(12);
    expect(engine.state.positionQ).toBeCloseTo(4);
    engine.seek(1);
    expect(engine.state.positionQ).toBeCloseTo(4);
    ctx.currentTime = ctx.live[0].started!.when + 3.5;
    engine.setVariant("dominant-iv");
    expect(engine.state.positionQ).toBeCloseTo(7);
  });

  it("can be cleared, carrying on from where it is", () => {
    engine.setLoop([4, 8]);
    playFor(5);
    engine.setLoop(null);
    expect(engine.state.loop).toBeNull();
    expect(engine.state.positionQ).toBeCloseTo(5.1);
    expect(ctx.live.every((s) => !s.loop)).toBe(true);
  });

  it("refuses an empty or backwards range", () => {
    engine.setLoop([8, 4]);
    expect(engine.state.loop).toBeNull();
    engine.setLoop([20, 24]);
    expect(engine.state.loop).toBeNull();
  });

  it("never ends the loop beyond the shortest stem", async () => {
    ctx.durations["voice-original.m4a"] = 7.95;
    await engine.load(fixtureSong());
    engine.setLoop([12, 16]);
    engine.play();
    for (const s of ctx.live) expect(s.loopEnd).toBeCloseTo(7.95);
  });
});

describe("a bad stem", () => {
  it.each([
    ["missing", (c: FakeContext) => (c.durations["voice-dominant-iv.m4a"] = -1)],
    ["unreadable", (c: FakeContext) => c.broken.add("voice-dominant-iv.m4a")],
    ["cut short", (c: FakeContext) => (c.durations["voice-dominant-iv.m4a"] = 5)],
  ])("%s: only its variant is disabled", async (_name, damage) => {
    damage(ctx);
    await engine.load(fixtureSong());
    expect(engine.state.failed).toEqual(["dominant-iv"]);
    expect(engine.state.status).toBe("ready");
    engine.setVariant("dominant-iv");
    expect(engine.state.variantId).toBe("original");
    engine.play();
    expect(ctx.level("voice-original.m4a")).toBe(1);
    expect(ctx.live).toHaveLength(2);
  });

  it("in the first variant: another one is selected", async () => {
    ctx.broken.add("voice-original.m4a");
    await engine.load(fixtureSong());
    expect(engine.state.variantId).toBe("dominant-iv");
  });

  it("shared by all: an error, and play does nothing", async () => {
    ctx.broken.add("band.m4a");
    await engine.load(fixtureSong());
    expect(engine.state.status).toBe("error");
    expect(engine.state.failed).toEqual(["original", "dominant-iv"]);
    engine.play();
    expect(ctx.sources).toHaveLength(0);
  });
});

describe("reloading", () => {
  it("lets only the newest load win and stops the old sound", async () => {
    await engine.load(fixtureSong());
    engine.play();
    const first = engine.load(fixtureSong());
    expect(ctx.live).toHaveLength(0);
    const song = fixtureSong();
    song.variants = [song.variants[1]];
    await Promise.all([first, engine.load(song)]);
    expect(engine.state.variantId).toBe("dominant-iv");
  });
});

describe("an audio context that will not run", () => {
  beforeEach(() => engine.load(fixtureSong()));

  it("pauses when the context leaves running, so that Play is offered", async () => {
    playFor(4);
    await Promise.resolve(); // resume() has answered
    ctx.setState("interrupted");
    expect(engine.state.status).toBe("ready");
    expect(engine.state.positionQ).toBeCloseTo(4);
    expect(ctx.live).toHaveLength(0);
  });

  it("ignores the state while the first resume is pending", async () => {
    ctx.resumes = "hold";
    engine.play();
    ctx.setState("suspended");
    expect(engine.state.status).toBe("playing");
    ctx.settleResume();
    await Promise.resolve();
    expect(engine.state.status).toBe("playing");
    ctx.setState("suspended");
    expect(engine.state.status).toBe("ready");
  });

  it("goes back to ready when resume is refused", async () => {
    ctx.resumes = "refuse";
    engine.play();
    await new Promise((r) => setTimeout(r, 0));
    expect(engine.state.status).toBe("ready");
    expect(ctx.live).toHaveLength(0);
  });

  it("stops listening when disposed", () => {
    expect(ctx.listening).toBe(1);
    engine.dispose();
    expect(ctx.listening).toBe(0);
  });
});

describe("no clicks, no repeats", () => {
  beforeEach(() => engine.load(fixtureSong()));

  /** The envelope gain between a source and its file's fade. */
  const envelope = (s: (typeof ctx.sources)[number]) => (s.outputs[0] as (typeof ctx.gains)[number]).gain;

  it("fades out before the sources stop on pause", () => {
    playFor(4);
    const playing = ctx.live;
    engine.pause();
    for (const s of playing) {
      expect(s.stoppedAt! - ctx.currentTime).toBeGreaterThan(0.004);
      expect(envelope(s).valueAt(ctx.currentTime)).toBeCloseTo(1);
      expect(envelope(s).valueAt(s.stoppedAt!)).toBeCloseTo(0);
    }
  });

  it("crossfades old and new sources on a restart", () => {
    playFor(4);
    const old = ctx.live;
    engine.seek(10);
    const fresh = ctx.live;
    const when = fresh[0].started!.when;
    for (const s of old) {
      expect(envelope(s).valueAt(when)).toBeCloseTo(1);
      expect(envelope(s).valueAt(s.stoppedAt!)).toBeCloseTo(0);
      expect(s.stoppedAt!).toBeGreaterThan(when);
    }
    for (const s of fresh) {
      expect(envelope(s).valueAt(when)).toBeCloseTo(0);
      expect(envelope(s).valueAt(when + 0.02)).toBeCloseTo(1);
    }
  });

  it.each([
    ["on", null, [0, 16]],
    ["off", [0, 16], null],
  ] as const)("turning the loop %s carries on from where playback will be", (_name, before, after) => {
    engine.setLoop(before && [before[0], before[1]]);
    playFor(5);
    const now = ctx.currentTime;
    engine.setLoop(after && [after[0], after[1]]);
    const { when, offset } = ctx.live[0].started!;
    // The old sources sound until `when`; by then they are (when - now) further on than 2.5 s.
    expect(offset).toBeCloseTo(2.5 + (when - now));
  });

  it("switches back half way through a crossfade from the level it had reached", () => {
    playFor(4);
    engine.setVariant("dominant-iv");
    ctx.currentTime += 0.015;
    expect(ctx.level("voice-original.m4a", ctx.currentTime)).toBeCloseTo(0.5);
    engine.setVariant("original");
    expect(ctx.level("voice-original.m4a", ctx.currentTime)).toBeCloseTo(0.5);
    expect(ctx.level("voice-dominant-iv.m4a", ctx.currentTime)).toBeCloseTo(0.5);
    expect(ctx.level("voice-original.m4a")).toBe(1);
    expect(ctx.level("voice-dominant-iv.m4a")).toBe(0);
  });
});

describe("a loop asked for before the song has loaded", () => {
  it("is applied once loading finishes", async () => {
    const done = engine.load(fixtureSong());
    engine.setLoop([4, 8]);
    await done;
    expect(engine.state.loop).toEqual([4, 8]);
    expect(engine.state.positionQ).toBe(4);
  });

  it("can be asked for before load, and does not carry to the next song", async () => {
    engine.setLoop([4, 8]);
    await engine.load(fixtureSong());
    expect(engine.state.loop).toEqual([4, 8]);
    await engine.load(fixtureSong());
    expect(engine.state.loop).toBeNull();
  });
});

describe("a stalled download", () => {
  it("is given up after the timeout and only disables its variant", async () => {
    engine = new PlayerEngine({ context: ctx as unknown as AudioContext, fetch: ctx.fetch, stemTimeoutMs: 20 });
    ctx.stalled.add("voice-dominant-iv.m4a");
    await engine.load(fixtureSong());
    expect(engine.state.status).toBe("ready");
    expect(engine.state.failed).toEqual(["dominant-iv"]);
    expect(ctx.aborted).toHaveLength(1);
  });
});

describe("playing the whole song from the top", () => {
  beforeEach(() => engine.load(fixtureSong()));

  it.each([["stopped", false], ["playing inside a loop", true]])("%s: no loop, from 0, playing", (_n, playing) => {
    engine.setLoop([4, 8]);
    if (playing) playFor(2);
    engine.playFromStart();
    expect(engine.state).toMatchObject({ status: "playing", loop: null });
    expect(ctx.live).toHaveLength(3);
    for (const s of ctx.live) expect(s).toMatchObject({ loop: false, started: { offset: 0 } });
  });

  it("sources replaced before they have started are never heard", () => {
    playFor(2);
    engine.seek(8);
    const unheard = ctx.live;
    engine.seek(12); // same task: the clock has not moved
    for (const s of unheard) expect(s.stoppedAt!).toBeLessThanOrEqual(s.started!.when);
  });
});
