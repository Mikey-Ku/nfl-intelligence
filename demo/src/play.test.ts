import { describe, expect, it } from "vitest";
import { fieldWindow, momentIndex, piles, playersAt, valueAt, type Placed } from "./play";
import type { Moment, Play } from "./types";

const frames: Moment[] = [
  { t: 0, p: [[1, 40, 20, 0, "QB", "", 0], [2, 50, 10, 1, "DEF", "D1", 0]] },
  { t: 0.1, p: [[1, 41, 20, 0, "QB", "", 0]] },
];

describe("playersAt", () => {
  it("slides a player between two moments and keeps one seen only in the first", () => {
    const at = playersAt(frames, 0.05);
    expect(at.find((p) => p.id === 1)!.x).toBeCloseTo(40.5);
    expect(at.find((p) => p.id === 2)!.x).toBe(50);
  });
  it("finds the moment at or before t", () => {
    expect(momentIndex(frames, -1)).toBe(0);
    expect(momentIndex(frames, 0.09)).toBe(0);
    expect(momentIndex(frames, 5)).toBe(1);
  });
});

describe("fieldWindow", () => {
  it("is at least 40 yards and stays on the field", () => {
    const play = { los: 5, to_gain: 15, frames } as unknown as Play;
    const [lo, hi] = fieldWindow(play);
    expect(lo).toBe(0);
    expect(hi - lo).toBeGreaterThanOrEqual(40);
  });
});

describe("piles", () => {
  it("groups pile members that stand together", () => {
    const p = (id: number, x: number, pile = true): Placed => ({ id, x, y: 20, side: 0, role: "OL", label: "", pile });
    const groups = piles([p(1, 40), p(2, 41.5), p(3, 43), p(4, 60), p(5, 41, false)]);
    expect(groups.map((g) => g.length).sort()).toEqual([1, 3]);
  });
});

describe("valueAt", () => {
  it("is the last value row at or before t", () => {
    const play = { value: [[0.5, 6, "R1", 0.8, 5], [1.0, 8, "R2", 0.7, 5]] } as unknown as Play;
    expect(valueAt(play, 0.2)).toBeNull();
    expect(valueAt(play, 0.7)![2]).toBe("R1");
    expect(valueAt(play, 3)![1]).toBe(8);
  });
});
