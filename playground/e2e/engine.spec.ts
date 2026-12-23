import { expect, test } from "@playwright/test";

// The engine in a real browser's Web Audio, rendered offline and read back sample by sample.
// Voice "a" is a ramp (sample value = place in the file), voice "b" the same ramp negated, the band
// silent, so every output sample says which place of which variant is sounding.
test("offline render: position, switch, loop and no clicks", async ({ page }, info) => {
  test.skip(info.project.name !== "desktop", "no layout involved");
  await page.goto("/");
  const result = await page.evaluate(async () => {
    const path = "/src/player/engine.ts";
    const { PlayerEngine } = await import(/* @vite-ignore */ path);
    const rate = 48000;
    const seconds = 8;
    const wav = (sign: number) => {
      const n = rate * seconds;
      const bytes = new ArrayBuffer(44 + n * 4);
      const d = new DataView(bytes);
      const word = (o: number, s: string) => [...s].forEach((c, i) => d.setUint8(o + i, c.charCodeAt(0)));
      word(0, "RIFF");
      d.setUint32(4, 36 + n * 4, true);
      word(8, "WAVEfmt ");
      d.setUint32(16, 16, true);
      d.setUint16(20, 3, true); // float
      d.setUint16(22, 1, true);
      d.setUint32(24, rate, true);
      d.setUint32(28, rate * 4, true);
      d.setUint16(32, 4, true);
      d.setUint16(34, 32, true);
      word(36, "data");
      d.setUint32(40, n * 4, true);
      for (let i = 0; i < n; i++) d.setFloat32(44 + 4 * i, (sign * 0.4 * i) / n, true);
      return bytes;
    };
    const signs: Record<string, number> = { band: 0, a: 1, b: -1 };
    const variant = (id: string) => ({
      id,
      stems: { band: { file: "band", length_s: seconds }, voice: { file: id, length_s: seconds } },
    });

    const ctx = new OfflineAudioContext(1, rate * 9, rate);
    const realResume = ctx.resume.bind(ctx);
    // Offline contexts refuse resume() before rendering and are never "running" to the engine.
    Object.defineProperty(ctx, "state", { get: () => "running" });
    ctx.resume = () => Promise.resolve();
    const engine = new PlayerEngine({
      context: ctx,
      fetch: async (file: string) => ({ ok: true, status: 200, arrayBuffer: async () => wav(signs[file]) }),
    });
    await engine.load({ bpm: 120, length_q: 16, variants: [variant("a"), variant("b")] });

    /** What the engine says after each step, to compare with what is heard a little later. */
    const said: { at: number; positionS: number; variant: string }[] = [];
    const step = (at: number, act: () => void) =>
      void ctx.suspend(at).then(() => {
        act();
        said.push({ at: ctx.currentTime, positionS: engine.state.positionQ * 0.5, variant: engine.state.variantId });
        void realResume();
      });
    step(1, () => engine.setVariant("b"));
    step(2, () => engine.setLoop([2, 12])); // 1 s to 6 s of the file
    step(3, () => engine.setLoop(null));
    step(4, () => engine.seek(2));
    step(5, () => engine.setLoop([2, 4])); // 1 s to 2 s: wraps on its own from here
    step(8, () => engine.setVariant("a"));
    engine.play();
    const samples = (await ctx.startRendering()).getChannelData(0);

    const heard = (t: number) => {
      const v = samples[Math.round(t * rate)];
      return { positionS: (Math.abs(v) / 0.4) * seconds, variant: v < 0 ? "b" : "a" };
    };
    // A click is a step between neighbouring samples. The loop's own wrap is left out.
    let worst = 0;
    for (let i = 1; i < rate * 5; i++) worst = Math.max(worst, Math.abs(samples[i] - samples[i - 1]));
    return {
      said,
      // 100 ms after each step: past every fade.
      later: said.map((s) => heard(s.at + 0.1)),
      wrapped: [heard(5.6), heard(6.6), heard(7.6)],
      worst,
      // Across "loop on" and "loop off" the sound just carries on: no 50 ms played twice.
      across: [2, 3].map((t) => heard(t + 0.1).positionS - heard(t - 0.01).positionS),
    };
  });

  expect(result.said).toHaveLength(6);
  result.said.forEach((said, i) => {
    const heard = result.later[i];
    expect(heard.variant, `step ${i}`).toBe(said.variant);
    // The position reported at a step is where the file is 100 ms later, give or take the 50 ms lead.
    const ahead = i === 1 || i === 2 || i === 3 || i === 4 ? 0.05 : 0.1;
    let error = Math.abs(heard.positionS - (said.positionS + ahead));
    if (i === 5) error = Math.min(error, Math.abs(error - 1)); // the 1 s loop may wrap in those 100 ms
    expect(error, `step ${i}`).toBeLessThan(0.02);
  });
  for (const gap of result.across) expect(Math.abs(gap - 0.11)).toBeLessThan(0.005);
  const [a, b, c] = result.wrapped.map((w) => w.positionS);
  expect(Math.abs(b - a)).toBeLessThan(0.005); // one loop round later, the same place
  expect(Math.abs(c - a)).toBeLessThan(0.005);
  expect(result.worst).toBeLessThan(0.002);
});
