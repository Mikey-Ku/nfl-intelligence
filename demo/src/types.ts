// The shapes scripts/export_demo.py writes.

/** One person at one moment: [id, x yd, y yd, side (0 offense, 1 defense), role, label, in a pile (1)]. */
export type Person = [number, number, number, 0 | 1, string, string, 0 | 1];

export interface Moment {
  t: number; // seconds from the snap
  p: Person[];
}

export interface ThrowOption {
  label: string;
  expected: number;
  catch: number;
  separation: number;
  depth: number;
}

export interface Play {
  id: string;
  synthetic: boolean;
  source: string;
  game_id?: string;
  info: Record<string, string | number | boolean | Record<string, number> | undefined>;
  colors: { offense: string; defense: string };
  los: number;
  to_gain: number | null;
  /** [t, value yd, best receiver, catch chance, typical value at t] */
  value: [number, number, string, number | null, number | null][];
  peak?: { t: number; value: number; best: string } | null;
  throw?: {
    target: string;
    thrown_at: number;
    arrived_at: number;
    rank: number;
    of: number;
    firm: boolean;
    options?: ThrowOption[];
  } | null;
  frames: Moment[];
}

export interface PlayEntry {
  id: string;
  synthetic: boolean;
  play: string;
  result: string;
  type: string;
  offense: string;
  defense: string;
}

export interface ModelResult {
  model: string;
  metric: string;
  value: number;
  baseline?: number;
  baseline_is: string;
  plays: number;
  when?: string;
  bins?: unknown;
}
