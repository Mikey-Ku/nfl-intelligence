// The play value over time as an SVG line: expected yards of the best throw available, the
// typical value from the same spot dashed beside it, the snap and the throw marked.
import type { Play } from "./types";

const NS = "http://www.w3.org/2000/svg";

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

export interface Chart {
  svg: SVGSVGElement;
  setTime(t: number): void;
}

export function makeChart(play: Play, t0: number, t1: number, onSeek: (t: number) => void): Chart {
  const W = 1000;
  const H = 150;
  const L = 36;
  const R = 12;
  const T = 12;
  const B = 24;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Play value over time" });
  const vals = play.value.flatMap((v) => [v[1], v[4] ?? v[1]]);
  const top = Math.max(10, Math.ceil((Math.max(0, ...vals) + 2) / 5) * 5);
  const sx = (t: number) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
  const sy = (y: number) => T + (1 - y / top) * (H - T - B);

  for (let y = 0; y <= top; y += 5) {
    svg.append(el("line", { x1: L, x2: W - R, y1: sy(y), y2: sy(y), class: "grid" }));
    const lab = el("text", { x: L - 6, y: sy(y) + 4, class: "tick", "text-anchor": "end" });
    lab.textContent = String(y);
    svg.append(lab);
  }
  for (let s = Math.ceil(t0); s <= t1; s++) {
    const lab = el("text", { x: sx(s), y: H - 6, class: "tick", "text-anchor": "middle" });
    lab.textContent = s === 0 ? "snap" : `${s > 0 ? "+" : ""}${s}s`;
    svg.append(lab);
  }
  svg.append(el("line", { x1: sx(0), x2: sx(0), y1: T, y2: H - B, class: "snap" }));
  if (play.throw) {
    svg.append(el("rect", {
      x: sx(play.throw.thrown_at), width: Math.max(1, sx(play.throw.arrived_at) - sx(play.throw.thrown_at)),
      y: T, height: H - T - B, class: "ball",
    }));
    const lab = el("text", { x: sx(play.throw.thrown_at) + 4, y: T + 12, class: "tick" });
    lab.textContent = "ball in the air";
    svg.append(lab);
  }
  if (play.value.length) {
    const typical = play.value.filter((v) => v[4] != null).map((v) => `${sx(v[0])},${sy(v[4]!)}`).join(" ");
    svg.append(el("polyline", { points: typical, class: "typical" }));
    const pts = play.value.map((v) => `${sx(v[0])},${sy(v[1])}`).join(" ");
    svg.append(el("polyline", { points: pts, class: "value" }));
  } else {
    const lab = el("text", { x: W / 2, y: H / 2, class: "empty", "text-anchor": "middle" });
    lab.textContent = play.info.play_type === "run" ? "Runs get a read and a formation but no value: the models score passes." : "No value on this play.";
    svg.append(lab);
  }
  const cursor = el("line", { x1: 0, x2: 0, y1: T, y2: H - B, class: "cursor" });
  svg.append(cursor);
  svg.addEventListener("click", (e) => {
    const box = svg.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * W;
    onSeek(t0 + ((x - L) / (W - L - R)) * (t1 - t0));
  });
  return {
    svg,
    setTime(t: number) {
      cursor.setAttribute("x1", String(sx(t)));
      cursor.setAttribute("x2", String(sx(t)));
    },
  };
}
