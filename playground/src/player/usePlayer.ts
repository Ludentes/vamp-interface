import { useEffect, useRef, useState } from "react";
import type { Part, Song } from "../types";
import { PlayerEngine, type PlayerState } from "./engine";

const IDLE: PlayerState = { status: "idle", positionQ: 0, variantId: "", loop: null, failed: [] };

/** A PlayerEngine for one song, and its state as React state. */
export function usePlayer(song: Song | null, baseUrl: string) {
  const [engine, setEngine] = useState<PlayerEngine | null>(null);
  const [state, setState] = useState<PlayerState>(IDLE);
  // Volumes (0..1) belong to the listener, not to one song's engine.
  const [volume, setVolumes] = useState<Record<Part, number>>({ voice: 1, band: 1 });
  const volumeRef = useRef(volume);

  useEffect(() => {
    if (!song) return;
    const context = new AudioContext();
    const player = new PlayerEngine({ context, baseUrl });
    for (const part of ["voice", "band"] as const) player.setGain(part, volumeRef.current[part]);
    const unsubscribe = player.subscribe(() => setState(player.state));
    setEngine(player);
    // For the browser tests, which compare it with what the audio nodes were told.
    if (import.meta.env.DEV) Object.assign(window, { playgroundEngine: player });
    void player.load(song);
    return () => {
      unsubscribe();
      player.dispose();
      void context.close();
      setEngine(null);
      setState(IDLE);
    };
  }, [song, baseUrl]);

  // Frames only redraw the position; the sound does not depend on them.
  useEffect(() => {
    if (!engine || state.status !== "playing") return;
    let frame = requestAnimationFrame(function tick() {
      setState(engine.state);
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [engine, state.status]);

  const setVolume = (part: Part, v: number) => {
    volumeRef.current = { ...volumeRef.current, [part]: v };
    setVolumes(volumeRef.current);
    engine?.setGain(part, v);
  };

  return { engine, state, volume, setVolume };
}
