// The empty home's pictures: one family, a dithered field in the theme's accent on its sunken ink, each card its own
// shape (Paper Shaders, WebGL). They hold still until their card is hovered, so the page is calm and the GPU idle.
import { Dithering } from "@paper-design/shaders-react";
import { useEffect, useState } from "react";

type Shape = "warp" | "simplex" | "dots" | "wave" | "ripple" | "swirl" | "sphere";

const read = () => {
  const s = getComputedStyle(document.documentElement);
  const v = (k: string, d: string) => s.getPropertyValue(k).trim() || d;
  return { back: v("--sunken", "#0a0b0c"), front: v("--accent", "#e0663f") };
};

/** The theme's colours, read again when the theme changes. */
function useInk() {
  const [ink, setInk] = useState(read);
  useEffect(() => {
    const o = new MutationObserver(() => setInk(read()));
    o.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    return () => o.disconnect();
  }, []);
  return ink;
}

const still = typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export function HomeArt({ shape, live, scale = 1 }: { shape: Shape; live: boolean; scale?: number }) {
  const { back, front } = useInk();
  return (
    <Dithering className="home-art" colorBack={back} colorFront={front} shape={shape} type="4x4" size={2}
      scale={scale} speed={live && !still ? 0.5 : 0} frame={12000} />
  );
}
