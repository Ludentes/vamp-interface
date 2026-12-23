import { useState } from "react";
import { Slider } from "@/components/ui/slider";

/** The position slider: while dragged the thumb follows the hand, and the player seeks once, on release. */
export function SeekSlider({
  label,
  positionQ,
  lengthQ,
  disabled,
  onSeek,
}: {
  label: string;
  positionQ: number;
  lengthQ: number;
  disabled?: boolean;
  onSeek: (q: number) => void;
}) {
  const [dragged, setDragged] = useState<number | null>(null);
  return (
    <Slider
      thumbLabel={label}
      min={0}
      max={lengthQ}
      step={1}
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
