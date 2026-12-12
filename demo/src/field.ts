// Draws the field from above on a canvas: turf, yard lines and numbers, the line of
// scrimmage and the line to gain, then every player as a disc in his side's colour.
import { fieldWindow, piles, playersAt, shortLabel, valueAt, type Placed } from "./play";
import type { Play } from "./types";

const WIDTH = 160 / 3; // the field is 53 1/3 yards wide
const HASH = [23.583, 29.75]; // hash marks, yards from the near sideline
const C = {
  turf: "#1b2b22",
  endZone: "#16231c",
  chalk: "rgba(255,255,255,0.16)",
  chalkStrong: "rgba(255,255,255,0.32)",
  numbers: "rgba(255,255,255,0.22)",
  los: "#eceef2",
  toGain: "#ffd23f",
  best: "#3ddc97",
  text: "#f0f1f4",
  muted: "#969ca8",
};

export interface View {
  x0: number;
  x1: number;
  scale: number; // pixels a yard
  pad: number;
}

export function makeView(play: Play, cssWidth: number): View {
  const [x0, x1] = fieldWindow(play);
  const pad = 14;
  return { x0, x1, scale: (cssWidth - 2 * pad) / (x1 - x0), pad };
}

export function viewHeight(v: View): number {
  return WIDTH * v.scale + 2 * v.pad;
}

function px(v: View, x: number, y: number): [number, number] {
  // y = 0 is the far sideline at the top, as on the broadcast's sideline view
  return [v.pad + (x - v.x0) * v.scale, v.pad + y * v.scale];
}

function drawTurf(ctx: CanvasRenderingContext2D, v: View): void {
  const [ax, ay] = px(v, v.x0, 0);
  const [bx, by] = px(v, v.x1, WIDTH);
  ctx.fillStyle = C.turf;
  roundRect(ctx, ax, ay, bx - ax, by - ay, 10);
  ctx.fill();
  ctx.save();
  roundRect(ctx, ax, ay, bx - ax, by - ay, 10);
  ctx.clip();
  for (const [lo, hi] of [[0, 10], [110, 120]]) {
    if (hi <= v.x0 || lo >= v.x1) continue;
    const [ex] = px(v, Math.max(lo, v.x0), 0);
    const [fx] = px(v, Math.min(hi, v.x1), 0);
    ctx.fillStyle = C.endZone;
    ctx.fillRect(ex, ay, fx - ex, by - ay);
  }
  for (let x = Math.ceil(v.x0); x <= v.x1; x++) {
    if (x < 10 || x > 110) continue;
    const [lx, ly] = px(v, x, 0);
    const [, ry] = px(v, x, WIDTH);
    if (x % 5 === 0) {
      ctx.strokeStyle = x % 10 === 0 || x === 10 || x === 110 ? C.chalkStrong : C.chalk;
      ctx.lineWidth = x === 10 || x === 110 ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(lx, ry);
      ctx.stroke();
    } else {
      ctx.strokeStyle = C.chalk;
      ctx.lineWidth = 1;
      for (const h of [0.6, ...HASH, WIDTH - 0.6]) {
        const [, hy] = px(v, x, h);
        ctx.beginPath();
        ctx.moveTo(lx, hy - 0.35 * v.scale);
        ctx.lineTo(lx, hy + 0.35 * v.scale);
        ctx.stroke();
      }
    }
    if (x % 10 === 0 && x > 10 && x < 110) {
      const n = x <= 60 ? x - 10 : 110 - x;
      ctx.fillStyle = C.numbers;
      ctx.font = `600 ${Math.round(2 * v.scale)}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const y of [9, WIDTH - 9]) {
        const [nx, ny] = px(v, x, y);
        ctx.fillText(String(n), nx, ny);
      }
    }
  }
  ctx.restore();
}

function line(ctx: CanvasRenderingContext2D, v: View, x: number, color: string, width: number): void {
  if (x < v.x0 || x > v.x1) return;
  const [ax, ay] = px(v, x, 0);
  const [, by] = px(v, x, WIDTH);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(ax, by);
  ctx.stroke();
}

function hull(points: [number, number][]): [number, number][] {
  const pts = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (pts.length < 3) return pts;
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: [number, number][] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: [number, number][] = [];
  for (const p of [...pts].reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function drawPile(ctx: CanvasRenderingContext2D, v: View, group: Placed[]): void {
  const r = 1.4 * v.scale;
  const pts: [number, number][] = [];
  for (const p of group) {
    const [x, y] = px(v, p.x, p.y);
    for (let k = 0; k < 8; k++) pts.push([x + r * Math.cos((k * Math.PI) / 4), y + r * Math.sin((k * Math.PI) / 4)]);
  }
  const h = hull(pts);
  ctx.beginPath();
  h.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.fillStyle = "rgba(255,255,255,0.08)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.55)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  const [cx, cy] = px(v, group.reduce((s, p) => s + p.x, 0) / group.length, Math.min(...group.map((p) => p.y)));
  ctx.fillStyle = C.text;
  ctx.font = `600 ${Math.max(10, Math.round(0.95 * v.scale))}px Inter, system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(`pile of ${group.length}`, cx, cy - r - 2);
}

export interface DrawOptions {
  trails: boolean;
  labels: boolean;
}

export function drawPlay(ctx: CanvasRenderingContext2D, v: View, play: Play, t: number, opt: DrawOptions): void {
  const w = ctx.canvas.width / devicePixelRatio;
  const h = ctx.canvas.height / devicePixelRatio;
  ctx.clearRect(0, 0, w, h);
  drawTurf(ctx, v);
  line(ctx, v, play.los, C.los, 2);
  if (play.to_gain != null) line(ctx, v, play.to_gain, C.toGain, 2);

  const players = playersAt(play.frames, t);
  const color = (p: Placed) => (p.side === 0 ? play.colors.offense : play.colors.defense);

  if (opt.trails) {
    const past = [0.25, 0.5, 0.75, 1.0].map((d) => new Map(playersAt(play.frames, t - d).map((p) => [p.id, p])));
    for (const p of players) {
      let prev: Placed = p;
      past.forEach((m, k) => {
        const q = m.get(p.id);
        if (!q) return;
        const [ax, ay] = px(v, prev.x, prev.y);
        const [bx, by] = px(v, q.x, q.y);
        ctx.strokeStyle = color(p);
        ctx.globalAlpha = 0.45 * (1 - k / past.length);
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();
        prev = q;
      });
    }
    ctx.globalAlpha = 1;
  }

  const groups = piles(players);
  for (const g of groups) drawPile(ctx, v, g);

  const value = t >= 0 ? valueAt(play, t) : null;
  const best = value && (!play.throw || t <= play.throw.thrown_at) ? value[2] : "";
  const thrown = play.throw && t >= play.throw.thrown_at;

  if (thrown && play.throw) {
    const qb = players.find((p) => p.role === "QB");
    const to = players.find((p) => p.label === play.throw!.target);
    if (qb && to) {
      const [ax, ay] = px(v, qb.x, qb.y);
      const [bx, by] = px(v, to.x, to.y);
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = C.text;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  const r = Math.max(5, 0.85 * v.scale);
  const taken: [number, number, number, number][] = []; // label boxes already drawn
  const free = (b: [number, number, number, number]) =>
    taken.every((o) => b[2] <= o[0] || b[0] >= o[2] || b[3] <= o[1] || b[1] >= o[3]);
  // named players first, so a name wins a spot over a role
  const order = [...players].sort((a, b) => Number(/^[A-Z]{1,3}\d*$/.test(a.label || a.role)) - Number(/^[A-Z]{1,3}\d*$/.test(b.label || b.role)));
  for (const p of players) {
    if (p.pile) continue;
    const [x, y] = px(v, p.x, p.y);
    if (best && p.label === best) {
      ctx.strokeStyle = C.best;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(x, y, r + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = color(p);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    if (p.role === "QB") {
      ctx.strokeStyle = C.text;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }
  if (!opt.labels) return;
  const size = Math.max(10, Math.round(0.9 * v.scale));
  ctx.font = `600 ${size}px Inter, system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  for (const p of players) {
    if (p.pile) continue;
    const [x, y] = px(v, p.x, p.y);
    taken.push([x - r, y - r, x + r, y + r]);
  }
  for (const p of order) {
    const name = shortLabel(p);
    if (p.pile || !name) continue;
    const [x, y] = px(v, p.x, p.y);
    const w = ctx.measureText(name).width;
    for (const base of [y - r - 2, y + r + 2 + size]) {
      const box: [number, number, number, number] = [x - w / 2 - 1, base - size, x + w / 2 + 1, base];
      if (!free(box)) continue;
      taken.push(box);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(14,16,20,0.85)";
      ctx.strokeText(name, x, base);
      ctx.fillStyle = C.text;
      ctx.fillText(name, x, base);
      break;
    }
  }
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
