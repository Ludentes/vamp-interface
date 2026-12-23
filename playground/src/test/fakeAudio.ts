// A fake AudioContext with a hand-driven clock. Buffers are described by the "file" that was fetched:
// the fetch returns the URL as bytes, and decode looks its duration up.

export class FakeParam {
  value: number;
  ramps: { target: number; at: number }[] = [];
  constructor(value: number) {
    this.value = value;
  }
  setValueAtTime(v: number) {
    this.value = v;
  }
  linearRampToValueAtTime(target: number, at: number) {
    this.ramps.push({ target, at });
    this.value = target;
  }
  cancelScheduledValues() {}
}

export class FakeGain {
  gain = new FakeParam(1);
  outputs: unknown[] = [];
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

  async resume() {
    this.state = "running";
  }
  createGain() {
    const g = new FakeGain();
    this.gains.push(g);
    return g;
  }
  createBufferSource() {
    const s = new FakeSource();
    this.sources.push(s);
    return s;
  }
  async decodeAudioData(bytes: ArrayBuffer) {
    const url = new TextDecoder().decode(bytes);
    const name = url.split("/").pop()!;
    if (this.broken.has(name)) throw new Error("cannot decode");
    return { duration: this.durations[name] ?? 8, url };
  }

  fetch = async (url: string) => {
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

  /** The gain a file is heard at: the product along source -> gain -> ... -> destination. */
  level(file: string) {
    const source = this.live.find((s) => s.buffer!.url.endsWith(file));
    if (!source) return 0;
    let level = 1;
    let node = source.outputs[0];
    while (node instanceof FakeGain) {
      level *= node.gain.value;
      node = node.outputs[0];
    }
    return node === this.destination ? level : 0;
  }
}
