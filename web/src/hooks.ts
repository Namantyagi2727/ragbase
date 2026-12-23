import { useEffect, useState, useSyncExternalStore } from "react";

export function useMediaQuery(query: string): boolean {
  return useSyncExternalStore(
    (changed) => {
      const list = matchMedia(query);
      list.addEventListener("change", changed);
      return () => list.removeEventListener("change", changed);
    },
    () => matchMedia(query).matches,
  );
}

/** Counts real seconds up to `length`. If the visitor prefers less motion, it only runs when they asked for it. */
export function useRaceClock(length: number, asked: boolean): number {
  const calm = useMediaQuery("(prefers-reduced-motion: reduce)");
  const [runs] = useState(asked || !calm);
  const [seconds, setSeconds] = useState(runs ? 0 : length);

  useEffect(() => {
    if (!runs) return;
    let frame = 0;
    const began = performance.now();
    const tick = () => {
      const now = Math.min((performance.now() - began) / 1000, length);
      setSeconds(now);
      if (now < length) frame = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(frame);
  }, [runs, length]);

  return seconds;
}
