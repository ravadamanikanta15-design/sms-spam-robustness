import { useEffect, useRef } from "react";

// A decorative ribbon of dots. The horizontal drift keeps the mesh visible when it folds.
export function Wave() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext("2d")!;
    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0,
      last = -100;
    const colors = Array.from({ length: 160 }, (_, i) => {
      const stops = [
        [255, 162, 88],
        [254, 78, 26],
        [255, 95, 54],
        [232, 84, 128],
        [147, 91, 236],
        [77, 89, 235],
        [129, 149, 255],
      ];
      const pos = (i / 160) * (stops.length - 1);
      const a = Math.floor(pos);
      return (
        "rgb(" +
        stops[a]
          .map((v, j) => Math.round(v + (stops[a + 1][j] - v) * (pos - a)))
          .join(",") +
        ")"
      );
    });
    function draw(t: number) {
      if (!motion.matches) frame = requestAnimationFrame(draw);
      if (t - last < 50 && t !== 0) return;
      last = t;
      const width = canvas.clientWidth,
        height = canvas.clientHeight;
      if (!width || !height || document.hidden) return;
      const dpi = Math.min(devicePixelRatio, 2);
      if (
        canvas.width !== Math.round(width * dpi) ||
        canvas.height !== Math.round(height * dpi)
      ) {
        canvas.width = Math.round(width * dpi);
        canvas.height = Math.round(height * dpi);
      }
      ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const phase = motion.matches ? 0 : t * 0.00045;
      const sin = Math.sin,
        cos = Math.cos;
      const n = Math.floor(width / 3.7);
      for (let j = 0; j < 73; j++) {
        const v = j / 72;
        for (let i = 0; i < n; i++) {
          const u = i / n;
          const x =
            u +
            0.075 * (v - 0.5) * cos(7 * u + phase * 0.3) +
            0.026 * sin(4 * v + u * 9 + phase * 0.28);
          const center =
            0.48 + 0.184 * sin(8.6 * u + 0.36 + phase * 0.21 + v * 2.3);
          const y =
            center +
            0.109 * sin(13 * u - v * 4 + 0.19 * phase) +
            0.15 * (v - 0.5) * cos(u * 11 + phase * 0.38) +
            0.038 * sin(9 * v + u * 7 + phase);
          const a =
            Math.max(0, Math.min(1, x * 6, (1 - x) * 7)) * (0.32 + 0.6 * v);
          const size = 0.75 + v * 0.85;
          ctx.globalAlpha = a;
          ctx.fillStyle =
            colors[
              Math.max(0, Math.min(159, Math.floor(160 * x + 4 * sin(v * 3))))
            ];
          ctx.fillRect(x * width, y * height, size, size);
        }
      }
      ctx.globalAlpha = 1;
    }
    function restart() {
      cancelAnimationFrame(frame);
      draw(0);
    }
    const observer = new ResizeObserver(restart);
    observer.observe(canvas);
    motion.addEventListener("change", restart);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      motion.removeEventListener("change", restart);
    };
  }, []);
  return <canvas ref={ref} aria-hidden className="wave" />;
}
