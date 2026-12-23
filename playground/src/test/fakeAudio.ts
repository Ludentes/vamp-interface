// A fake AudioContext with a hand-driven clock. Buffers are described by the "file" that was fetched:
// the fetch returns the URL as bytes, and decode looks its duration up.

type Event = { kind: "set" | "ramp"; v: number; t: number };

/** An AudioParam with its timeline, read against the fake clock, so a ramp can be caught half way. */
export class FakeParam {
  events: Event[] = [];
  ramps: { target: number; at: number }[] = [];
  private initial: number;
  private readonly now: () => number;
  constructor(initial: number, now: () => number) {
    this.initial = initial;
    this.now = now;
  }
  get value() {
    return this.valueAt(this.now());
  }
  set value(v: number) {
    this.initial = v;
    this.events = [];
  }
  setValueAtTime(v: number, t: number) {
    this.events.push({ kind: "set", v, t });
  }
  linearRampToValueAtTime(v: number, t: number) {
    this.ramps.push({ target: v, at: t });
    this.events.push({ kind: "ramp", v, t });
  }
  cancelScheduledValues(t: number) {
    this.events = this.events.filter((e) => e.t < t);
  }
  valueAt(t: number) {
    let v = this.initial;
    let from = -Infinity;
    for (const e of this.events) {
      if (e.t <= t) {
        v = e.v;
        from = e.t;
      } else {
        if (e.kind === "ramp" && from > -Infinity) v += ((e.v - v) * (t - from)) / (e.t - from);
        break;
      }
    }
    return v;
  }
}

export class FakeGain {
  gain: FakeParam;
  outputs: unknown[] = [];
  constructor(now: () => number) {
    this.gain = new FakeParam(1, now);
  }
  connect(node: unknown) {
    this.outputs.push(node);
    return node;
  }
  disconnect() {
    this.outputs = [];
  }
}

export class FakeSource extends FakeGain {
  buffer: { duration: number; url: string } | null = null;
  loop = false;
  loopStart = 0;
  loopEnd = 0;
  onended: (() => void) | null = null;
  started: { when: number; offset: number } | null = null;
  stoppedAt: number | null = null;
  start(when = 0, offset = 0) {
    this.started = { when, offset };
  }
  stop(when = 0) {
    this.stoppedAt = when;
  }
}

export class FakeContext {
  currentTime = 100;
  state = "suspended";
  destination = {};
  sources: FakeSource[] = [];
  gains: FakeGain[] = [];
  durations: Record<string, number> = {};
  broken = new Set<string>();

  private listeners = new Set<() => void>();
  /** "grant" starts at once; "refuse" rejects; "hold" waits for `settleResume`. */
  resumes: "grant" | "refuse" | "hold" = "grant";
  settleResume: () => void = () => {};

  resume() {
    if (this.resumes === "refuse") return Promise.reject(new Error("not allowed"));
    if (this.resumes === "grant") {
      this.setState("running");
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      this.settleResume = () => {
        this.setState("running");
        resolve();
      };
    });
  }
  setState(state: string) {
    this.state = state;
    for (const listener of this.listeners) listener();
  }
  addEventListener(_type: "statechange", listener: () => void) {
    this.listeners.add(listener);
  }
  removeEventListener(_type: "statechange", listener: () => void) {
    this.listeners.delete(listener);
  }
  get listening() {
    return this.listeners.size;
  }
  createGain() {
    const g = new FakeGain(() => this.currentTime);
    this.gains.push(g);
    return g;
  }
  createBufferSource() {
    const s = new FakeSource(() => this.currentTime);
    this.sources.push(s);
    return s;
  }
  async decodeAudioData(bytes: ArrayBuffer) {
    const url = new TextDecoder().decode(bytes);
    const name = url.split("/").pop()!;
    if (this.broken.has(name)) throw new Error("cannot decode");
    return { duration: this.durations[name] ?? 8, url };
  }

  /** File names whose download never finishes, until aborted. */
  stalled = new Set<string>();
  aborted: string[] = [];

  fetch = async (url: string, init?: { signal?: AbortSignal }) => {
    if (this.stalled.has(url.split("/").pop()!)) {
      return new Promise<never>((_, reject) =>
        init?.signal?.addEventListener("abort", () => {
          this.aborted.push(url);
          reject(new Error("aborted"));
        }),
      );
    }
    const name = url.split("/").pop()!;
    return {
      ok: this.durations[name] !== -1,
      status: this.durations[name] !== -1 ? 200 : 404,
      arrayBuffer: async () => new TextEncoder().encode(url).buffer as ArrayBuffer,
    };
  };

  /** Sources started and not told to stop. */
  get live() {
    return this.sources.filter((s) => s.started && s.stoppedAt === null);
  }

  /** The gain a file is heard at once ramps have finished (or at time `t`): the product along
   * source -> gain -> ... -> destination. */
  level(file: string, t = Infinity) {
    const source = this.live.find((s) => s.buffer!.url.endsWith(file));
    if (!source) return 0;
    let level = 1;
    let node = source.outputs[0];
    while (node instanceof FakeGain) {
      level *= node.gain.valueAt(t);
      node = node.outputs[0];
    }
    return node === this.destination ? level : 0;
  }
}
