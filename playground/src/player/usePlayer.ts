import { useEffect, useState } from "react";
import type { Song } from "../types";
import { PlayerEngine, type PlayerState } from "./engine";

const IDLE: PlayerState = { status: "idle", positionQ: 0, variantId: "", loop: null, failed: [] };

/** A PlayerEngine for one song, and its state as React state. */
export function usePlayer(song: Song | null, baseUrl: string) {
  const [engine, setEngine] = useState<PlayerEngine | null>(null);
  const [state, setState] = useState<PlayerState>(IDLE);

  useEffect(() => {
    if (!song) return;
    const context = new AudioContext();
    const player = new PlayerEngine({ context, baseUrl });
    const unsubscribe = player.subscribe(() => setState(player.state));
    setEngine(player);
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

  return { engine, state };
}
