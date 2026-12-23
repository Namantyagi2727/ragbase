import { useCallback, useEffect, useState, useSyncExternalStore } from "react";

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

/** Counts real seconds up to `length`. Starts by itself unless the visitor prefers less motion. */
export function useRaceClock(length: number) {
  const calm = useMediaQuery("(prefers-reduced-motion: reduce)");
  const [run, setRun] = useState(calm ? 0 : 1);
  const [seconds, setSeconds] = useState(calm ? length : 0);

  useEffect(() => {
    if (run === 0) return;
    let frame = 0;
    const began = performance.now();
    const tick = () => {
      const now = Math.min((performance.now() - began) / 1000, length);
      setSeconds(now);
      if (now < length) frame = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(frame);
  }, [run, length]);

  const replay = useCallback(() => setRun((n) => n + 1), []);
  return { seconds, run, replay };
}
