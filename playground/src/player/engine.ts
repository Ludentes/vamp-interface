import type { Part, Song } from "../types";

export type Status = "idle" | "loading" | "ready" | "playing" | "error";

export interface PlayerState {
  status: Status;
  positionQ: number;
  variantId: string;
  loop: [number, number] | null;
  /** Ids of the variants that have a missing, unreadable or cut-short stem. */
  failed: string[];
}

export interface EngineOptions {
  context: AudioContext;
  /** Folder of song.json, with a trailing slash; stem files are relative to it. */
  baseUrl?: string;
  fetch?: (
    url: string,
    init?: { signal?: AbortSignal },
  ) => Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }>;
  /** A stem that is not downloaded and decoded within this time is given up. */
  stemTimeoutMs?: number;
}

const CROSSFADE_S = 0.03;
/** Sources are scheduled this far ahead so that all of them get the same start time. */
const START_LEAD_S = 0.05;
/** Sources are faded in and out over this time, so that a pause or a jump does not click. */
const EDGE_FADE_S = 0.01;
/** A decode this much shorter than the declared length counts as cut short. */
const SHORT_TOLERANCE_S = 0.1;

const PARTS: Part[] = ["band", "voice"];

/** One audio file. Variants that name the same file share it, so it is never faded or doubled. */
interface Track {
  part: Part;
  file: string;
  buffer: AudioBuffer;
  fade: GainNode;
  source: AudioBufferSourceNode | null;
  /** Clock time at which the running source begins. */
  startsAt: number;
  /** The running source's own fade in and out. */
  envelope: GainNode | null;
}

/**
 * Plays every variant's stems at once, started on one clock time, and lets you hear one of them.
 * Position comes from the audio clock and loops are done by the audio nodes themselves, so nothing
 * depends on timers or animation frames (which a background tab throttles).
 */
export class PlayerEngine {
  private readonly context: AudioContext;
  private readonly baseUrl: string;
  private readonly fetch: NonNullable<EngineOptions["fetch"]>;
  private readonly partGain: Record<Part, GainNode>;
  private readonly listeners = new Set<() => void>();

  private song: Song | null = null;
  private tracks: Track[] = [];
  private status: Status = "idle";
  private variantId = "";
  private loop: [number, number] | null = null;
  private failed: string[] = [];
  /** Where playback is when stopped, or where the running sources began. */
  private anchorQ = 0;
  /** Clock time at which the running sources began. */
  private anchorTime = 0;
  private loadCount = 0;
  private playCount = 0;
  /** True from play() until the context has answered resume(). */
  private resuming = false;
  private pendingLoop: [number, number] | null = null;
  private readonly stemTimeoutMs: number;

  constructor(options: EngineOptions) {
    this.context = options.context;
    this.baseUrl = options.baseUrl ?? "";
    this.fetch = options.fetch ?? ((url, init) => globalThis.fetch(url, init));
    this.stemTimeoutMs = options.stemTimeoutMs ?? 30_000;
    this.partGain = { band: this.context.createGain(), voice: this.context.createGain() };
    for (const part of PARTS) this.partGain[part].connect(this.context.destination);
    this.context.addEventListener("statechange", this.onStateChange);
  }

  get state(): PlayerState {
    return {
      status: this.status,
      positionQ: this.position(),
      variantId: this.variantId,
      loop: this.loop && [this.loop[0], this.loop[1]],
      failed: [...this.failed],
    };
  }

  /** Length of the song in quarters. */
  get durationQ(): number {
    return this.song?.length_q ?? 0;
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async load(song: Song): Promise<void> {
    const load = ++this.loadCount;
    this.release();
    this.song = song;
    this.status = "loading";
    this.variantId = song.variants[0]?.id ?? "";
    this.loop = null;
    this.failed = [];
    this.anchorQ = 0;
    this.emit();

    const wanted = new Map<string, { part: Part; file: string; length_s: number }>();
    for (const variant of song.variants) {
      for (const part of PARTS) {
        const stem = variant.stems[part];
        if (stem) wanted.set(trackKey(part, stem.file), { part, ...stem });
      }
    }
    const decoded = await Promise.all(
      [...wanted.values()].map(async (stem) => ({ ...stem, buffer: await this.decode(stem.file, stem.length_s) })),
    );
    if (load !== this.loadCount) return;

    for (const { part, file, buffer } of decoded) {
      if (!buffer) continue;
      const fade = this.context.createGain();
      fade.connect(this.partGain[part]);
      this.tracks.push({ part, file, buffer, fade, source: null, envelope: null, startsAt: 0 });
    }
    this.failed = song.variants
      .filter((v) => PARTS.some((part) => {
        const file = v.stems[part]?.file;
        return file !== undefined && !this.tracks.some((t) => t.part === part && t.file === file);
      }))
      .map((v) => v.id);
    const first = song.variants.find((v) => !this.failed.includes(v.id));
    if (first) {
      this.variantId = first.id;
      for (const track of this.tracks) track.fade.gain.value = this.heard(track) ? 1 : 0;
      this.status = "ready";
      const range = this.pendingLoop && this.clampLoop(this.pendingLoop);
      if (range) {
        this.loop = range;
        this.anchorQ = range[0];
      }
    } else {
      this.status = "error";
    }
    this.pendingLoop = null;
    this.emit();
  }

  play(): void {
    if (this.status !== "ready") return;
    // Must be called within the tap: browsers keep audio suspended until then.
    this.resuming = true;
    const attempt = ++this.playCount;
    const answered = (granted: boolean) => {
      if (attempt !== this.playCount) return;
      this.resuming = false;
      if (granted) this.onStateChange();
      else this.pause();
    };
    this.context.resume().then(
      () => answered(true),
      () => answered(false),
    );
    if (this.anchorQ >= this.durationQ) this.anchorQ = this.loop?.[0] ?? 0;
    this.status = "playing";
    this.start(this.anchorQ);
    this.emit();
  }

  pause(): void {
    if (this.status !== "playing") return;
    this.anchorQ = this.position();
    this.status = "ready";
    this.stopSources(this.context.currentTime);
    this.emit();
  }

  /** The whole song from the top, playing: drops the loop. */
  playFromStart(): void {
    if (this.status !== "ready" && this.status !== "playing") return;
    this.loop = null;
    this.anchorQ = 0;
    if (this.status === "ready") this.play();
    else this.moveTo(0);
  }

  /** Move to `q`; with a loop set, a place outside it means the loop's start. */
  seek(q: number): void {
    if (this.status !== "ready" && this.status !== "playing") return;
    let to = Math.min(Math.max(q, 0), this.durationQ);
    if (this.loop && (to < this.loop[0] || to >= this.loop[1])) to = this.loop[0];
    this.moveTo(to);
  }

  setVariant(id: string): void {
    if (this.status !== "ready" && this.status !== "playing") return;
    if (this.failed.includes(id) || !this.song?.variants.some((v) => v.id === id)) return;
    const before = new Map(this.tracks.map((t) => [t, this.heard(t)]));
    this.variantId = id;
    for (const track of this.tracks) {
      const on = this.heard(track);
      if (on !== before.get(track)) this.ramp(track.fade.gain, on ? 1 : 0);
    }
    this.emit();
  }

  /** Before the song is loaded the range is remembered and applied once it is. */
  setLoop(range: [number, number] | null): void {
    if (this.status === "idle" || this.status === "loading") {
      this.pendingLoop = range && [range[0], range[1]];
      return;
    }
    if (this.status === "error") return;
    // New sources take over a moment from now; take the place the old ones will have reached by then.
    const at = this.positionAt(this.context.currentTime + (this.status === "playing" ? START_LEAD_S : 0));
    if (range) {
      const loop = this.clampLoop(range);
      if (!loop) return;
      this.loop = loop;
      this.moveTo(at >= loop[0] && at < loop[1] ? at : loop[0]);
    } else {
      this.loop = null;
      this.moveTo(at);
    }
  }

  setGain(part: Part, v: number): void {
    this.ramp(this.partGain[part].gain, Math.min(Math.max(v, 0), 1));
  }

  dispose(): void {
    this.context.removeEventListener("statechange", this.onStateChange);
    this.playCount++;
    this.loadCount++;
    this.release();
    this.status = "idle";
    this.listeners.clear();
  }

  private async decode(file: string, length: number): Promise<AudioBuffer | null> {
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), this.stemTimeoutMs);
    const work = async () => {
      const response = await this.fetch(this.baseUrl + file, { signal: abort.signal });
      if (!response.ok) return null;
      const buffer = await this.context.decodeAudioData(await response.arrayBuffer());
      return buffer.duration < length - SHORT_TOLERANCE_S ? null : buffer;
    };
    const timedOut = new Promise<null>((resolve) => abort.signal.addEventListener("abort", () => resolve(null)));
    try {
      return await Promise.race([work(), timedOut]);
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  private clampLoop(range: [number, number]): [number, number] | null {
    // A loop running past the end of a stem would shorten that stem's round only, and split them.
    const shortest = Math.min(...this.tracks.map((t) => t.buffer.duration)) / this.secondsPerQuarter();
    const from = Math.max(range[0], 0);
    const to = Math.min(range[1], this.durationQ, shortest);
    return from < to ? [from, to] : null;
  }

  private readonly onStateChange = (): void => {
    // A suspended, interrupted or closed context makes no sound: do not claim to be playing.
    if (!this.resuming && this.context.state !== "running") this.pause();
  };

  private heard(track: Track): boolean {
    const variant = this.song?.variants.find((v) => v.id === this.variantId);
    return variant?.stems[track.part]?.file === track.file;
  }

  private secondsPerQuarter(): number {
    return 60 / (this.song?.bpm ?? 60);
  }

  private position(): number {
    return this.positionAt(this.context.currentTime);
  }

  /** Where playback is at clock time `time`, given the running sources. */
  private positionAt(time: number): number {
    if (this.status !== "playing") return this.anchorQ;
    const elapsed = Math.max(0, time - this.anchorTime);
    let q = this.anchorQ + elapsed / this.secondsPerQuarter();
    if (this.loop && q >= this.loop[1]) {
      const [from, to] = this.loop;
      q = from + ((q - from) % (to - from));
    }
    return Math.min(q, this.durationQ);
  }

  private moveTo(q: number): void {
    this.anchorQ = q;
    if (this.status === "playing") this.start(q);
    this.emit();
  }

  /** (Re)start all tracks at `q` on one clock time. */
  private start(q: number): void {
    const when = this.context.currentTime + START_LEAD_S;
    this.stopSources(when);
    this.anchorQ = q;
    this.anchorTime = when;
    const spq = this.secondsPerQuarter();
    let longest: Track | null = null;
    for (const track of this.tracks) {
      const source = this.context.createBufferSource();
      source.buffer = track.buffer;
      if (this.loop) {
        source.loop = true;
        source.loopStart = this.loop[0] * spq;
        source.loopEnd = this.loop[1] * spq;
      }
      const envelope = this.context.createGain();
      envelope.gain.setValueAtTime(0, when);
      envelope.gain.linearRampToValueAtTime(1, when + EDGE_FADE_S);
      source.connect(envelope);
      envelope.connect(track.fade);
      source.start(when, q * spq);
      track.source = source;
      track.envelope = envelope;
      track.startsAt = when;
      if (!longest || track.buffer.duration > longest.buffer.duration) longest = track;
    }
    if (longest?.source) longest.source.onended = () => this.finish();
  }

  private finish(): void {
    this.stopSources(this.context.currentTime);
    this.status = "ready";
    this.anchorQ = this.loop?.[0] ?? 0;
    this.emit();
  }

  /** Fade the running sources out from clock time `at`, then stop them. */
  private stopSources(at: number): void {
    for (const track of this.tracks) {
      const { source, envelope } = track;
      if (!source || !envelope) continue;
      source.onended = () => envelope.disconnect();
      if (at <= track.startsAt) {
        source.stop(at); // not begun: nothing to fade, and nothing of it may sound
      } else {
        envelope.gain.cancelScheduledValues(at);
        envelope.gain.setValueAtTime(1, at);
        envelope.gain.linearRampToValueAtTime(0, at + EDGE_FADE_S);
        source.stop(at + EDGE_FADE_S);
      }
      track.source = null;
      track.envelope = null;
    }
  }

  private release(): void {
    this.stopSources(this.context.currentTime);
    this.tracks = [];
  }

  private ramp(param: AudioParam, to: number): void {
    const now = this.context.currentTime;
    const from = param.value;
    param.cancelScheduledValues(now);
    param.setValueAtTime(from, now);
    param.linearRampToValueAtTime(to, now + CROSSFADE_S);
  }

  private emit(): void {
    for (const listener of this.listeners) listener();
  }
}

export function quartersPerBar(metre: string): number {
  const [beats, unit] = metre.split("/").map(Number);
  return (beats * 4) / unit;
}

function trackKey(part: Part, file: string): string {
  return `${part}:${file}`;
}
