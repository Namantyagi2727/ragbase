import type { Color } from "./data.ts";

/** Every approach keeps its own shape as well as its colour. */
const SHAPES: Record<Color, string> = {
  yellow: "M-6.5 0a6.5 6.5 0 1 0 13 0a6.5 6.5 0 1 0-13 0z",
  green: "M0-8L8 0L0 8L-8 0z",
  blue: "M-6.5-6.5H6.5V6.5H-6.5z",
  pink: "M0-7.5L7.5 6H-7.5z",
};

interface Props { color: Color; wrong?: boolean; at?: string }

export function Mark({ color, wrong, at }: Props) {
  return (
    <svg className={`mark ${color}`} viewBox="-10 -10 20 20" aria-hidden="true" style={at ? { left: at } : undefined}>
      <path className="shape" d={SHAPES[color]} />
      {wrong && <path className="cross" d="M-8.5-8.5L8.5 8.5M8.5-8.5L-8.5 8.5" />}
    </svg>
  );
}
