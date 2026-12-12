// Pure helpers: where everyone is at a time between two exported moments, what part of the
// field to show, and which players stand in a pile. No drawing here, so it can be tested.
import type { Moment, Person, Play } from "./types";

export interface Placed {
  id: number;
  x: number;
  y: number;
  side: 0 | 1;
  role: string;
  label: string;
  pile: boolean;
}

/** Index of the last moment at or before t (0 if t is before the first). */
export function momentIndex(frames: Moment[], t: number): number {
  let lo = 0;
  let hi = frames.length - 1;
  if (hi < 0 || t <= frames[0].t) return 0;
  if (t >= frames[hi].t) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

function place(p: Person): Placed {
  return { id: p[0], x: p[1], y: p[2], side: p[3], role: p[4], label: p[5], pile: p[6] === 1 };
}

/** Everyone at time t: each player who is in both neighbouring moments slides between them;
 * a player in only the earlier one stays where he was. */
export function playersAt(frames: Moment[], t: number): Placed[] {
  if (!frames.length) return [];
  const i = momentIndex(frames, t);
  const a = frames[i];
  const b = frames[Math.min(i + 1, frames.length - 1)];
  const span = b.t - a.t;
  const f = span > 0 ? Math.min(1, Math.max(0, (t - a.t) / span)) : 0;
  const next = new Map(b.p.map((p) => [p[0], p]));
  return a.p.map((p) => {
    const q = next.get(p[0]);
    const out = place(p);
    if (q && f > 0) {
      out.x = p[1] + (q[1] - p[1]) * f;
      out.y = p[2] + (q[2] - p[2]) * f;
    }
    return out;
  });
}

/** The stretch of field to draw, in yards along it: every position in the play plus a margin,
 * at least `min` long, clamped to the field's 0 to 120. */
export function fieldWindow(play: Play, margin = 6, min = 40): [number, number] {
  let lo = play.los;
  let hi = play.los;
  for (const m of play.frames) {
    for (const p of m.p) {
      lo = Math.min(lo, p[1]);
      hi = Math.max(hi, p[1]);
    }
  }
  if (play.to_gain != null) hi = Math.max(hi, play.to_gain);
  lo -= margin;
  hi += margin;
  if (hi - lo < min) {
    const c = (lo + hi) / 2;
    lo = c - min / 2;
    hi = c + min / 2;
  }
  if (lo < 0) [lo, hi] = [0, hi - lo];
  if (hi > 120) [lo, hi] = [Math.max(0, lo - (hi - 120)), 120];
  return [lo, hi];
}

/** Players marked as in a pile, grouped by who stands within `reach` yards of whom. */
export function piles(players: Placed[], reach = 2.5): Placed[][] {
  const inPile = players.filter((p) => p.pile);
  const groups: Placed[][] = [];
  const seen = new Set<number>();
  for (const p of inPile) {
    if (seen.has(p.id)) continue;
    const group: Placed[] = [];
    const stack = [p];
    seen.add(p.id);
    while (stack.length) {
      const q = stack.pop()!;
      group.push(q);
      for (const r of inPile) {
        if (!seen.has(r.id) && Math.hypot(r.x - q.x, r.y - q.y) <= reach) {
          seen.add(r.id);
          stack.push(r);
        }
      }
    }
    groups.push(group);
  }
  return groups;
}

/** The value row in force at time t (the last one at or before it), or null before the first. */
export function valueAt(play: Play, t: number): Play["value"][number] | null {
  let out: Play["value"][number] | null = null;
  for (const v of play.value) {
    if (v[0] <= t) out = v;
    else break;
  }
  return out;
}

/** The name a player goes by on the field: a read name or number, else his role. */
export function shortLabel(p: Placed): string {
  if (p.label) return p.label;
  return p.role === "OL" || p.role === "DL" ? "" : p.role;
}
