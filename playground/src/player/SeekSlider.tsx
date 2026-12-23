import { useState } from "react";
import { Slider } from "@/components/ui/slider";

/** The position slider: while dragged the thumb follows the hand, and the player seeks once, on release. */
export function SeekSlider({
  label,
  valueText,
  positionQ,
  minQ = 0,
  maxQ,
  stepQ = 1,
  disabled,
  onSeek,
}: {
  label: string;
  /** The place in words, for screen readers. */
  valueText?: (q: number) => string;
  positionQ: number;
  /** The stretch the slider covers: the loop, or the whole song. */
  minQ?: number;
  maxQ: number;
  stepQ?: number;
  disabled?: boolean;
  onSeek: (q: number) => void;
}) {
  const [dragged, setDragged] = useState<number | null>(null);
  return (
    <Slider
      thumbLabel={label}
      thumbValueText={valueText?.(dragged ?? positionQ)}
      min={minQ}
      max={maxQ}
      step={stepQ}
      value={[dragged ?? positionQ]}
      disabled={disabled}
      onValueChange={([q]) => setDragged(q)}
      onValueCommit={([q]) => {
        setDragged(null);
        onSeek(q);
      }}
      // A drag that ends where it started commits nothing.
      onLostPointerCapture={() => setDragged(null)}
    />
  );
}
