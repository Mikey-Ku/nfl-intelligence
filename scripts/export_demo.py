"""Export plays for the browser demo (demo/): positions in yards, the play's read and its value,
as small JSON files the page draws. Nothing from the film goes out: no frames, no pixels, no
boxes, only where each player stood on the field and what the play log says.

    uv run python scripts/export_demo.py --sample                 # the synthetic play only
    uv run python scripts/export_demo.py --runs outputs/v14 --plays demo/plays.txt

`demo/plays.txt` lists the plays to export, one `clip shot` per line (e.g. `live-06 2`). Which
real plays are published is Michael's call: real exports go to demo/public/export/plays/, which
is gitignored until he picks them.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo" / "public" / "export"
HZ = 10.0                  # positions a second in the export
BEFORE = 3.0               # s of the line-up kept before the snap
AFTER = 9.0                # s kept after the snap at most
OFFENSE_ROLES = {"QB", "REC", "OL"}
DEFENSE_ROLES = {"DEF", "DL"}
KEEP = ("play", "quarter", "clock", "down", "distance", "offense", "defense", "play_type", "result", "yards", "epa",
        "offense_look", "defense_look", "personnel", "package", "coverage_read", "charted", "rushers", "closest_rush",
        "air_yards", "target", "anchored_by")


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _r(v: float, n: int = 2) -> float:
    return float(round(v, n))


def side_of_team(frames) -> dict[int, str]:
    """Which jersey group is the offense: the one most of the offense's roles came from."""
    votes = {0: [0, 0], 1: [0, 0]}
    for f in frames:
        for p in f.players:
            if p.team in votes and p.role in OFFENSE_ROLES:
                votes[p.team][0] += 1
            elif p.team in votes and p.role in DEFENSE_ROLES:
                votes[p.team][1] += 1
    off = 0 if votes[0][0] - votes[0][1] >= votes[1][0] - votes[1][1] else 1
    return {off: "offense", 1 - off: "defense"}


def export_play(frames, log: dict, clip: str) -> dict:
    """One play: the read, the value over time and the players' positions at HZ, times from the snap."""
    from nfl_intel import style

    snap = float(log["snap"])
    shown = [f for f in frames if f.anchored and snap - BEFORE <= f.t <= snap + AFTER]
    if not shown:
        raise ValueError(f"{clip} shot {log['shot']}: no anchored frames around the snap")
    teams = side_of_team(shown)
    times = np.array([f.t for f in shown])
    out_frames = []
    for t in np.arange(max(times[0], snap - BEFORE), min(times[-1], snap + AFTER) + 1e-6, 1 / HZ):
        f = shown[int(np.argmin(np.abs(times - t)))]
        people = []
        for p in f.players:
            if p.field_yd is None or p.role == "OFF":
                continue
            side = "offense" if p.role in OFFENSE_ROLES else "defense" if p.role in DEFENSE_ROLES else teams.get(p.team)
            if side is None:
                continue
            x, y = p.field_yd
            people.append([p.slot if p.slot is not None else 1000 + p.track_id, _r(x), _r(y),
                           0 if side == "offense" else 1, p.role or "", p.label or "", 1 if p.pile else 0])
        out_frames.append({"t": _r(t - snap), "p": people})
    colors = style.play_colors(log.get("offense"), log.get("defense"))
    los = 110.0 - float(log["yards_to_goal"])
    throw = log.get("throw") or None
    if throw:
        throw = {k: throw[k] for k in ("target", "thrown_at", "arrived_at", "rank", "of", "firm", "options") if k in throw}
    return {
        "id": f"{clip}-{log['shot']}",
        "synthetic": False,
        "source": f"{clip}, shot {log['shot']}",
        "game_id": log.get("game_id"),
        "info": {k: log[k] for k in KEEP if log.get(k) is not None},
        "colors": {"offense": _hex(colors["offense"]), "defense": _hex(colors["defense"])},
        "los": _r(los),
        "to_gain": _r(min(110.0, los + float(log["distance"]))) if log.get("distance") else None,
        "value": [[v["t"], v["value"], v.get("best") or "", v.get("catch"), v.get("typical")] for v in log.get("value") or []],
        "peak": log.get("peak"),
        "throw": throw,
        "frames": out_frames,
    }


def synthetic_play(seed: int = 7) -> dict:
    """A made-up pass play in the same format, so the page works with no real play published.
    Shotgun 2x2 against a single-high zone; the slot on the right comes open on a seam."""
    rng = np.random.default_rng(seed)
    los, mid = 45.0, 26.65
    offense = {  # label: (x behind/ahead of the line, y), route as (dx, dy) per second after the snap
        "QB": ((-5.0, mid), [(-1.6, 0.0)] * 2 + [(0, 0)] * 8),
        "RB": ((-5.5, mid + 2.5), [(0.5, 2.0)] * 3 + [(2.0, 0.5)] * 7),
        "X": ((-0.5, 8.0), [(6.0, 0.0)] * 3 + [(4.0, 3.5)] * 7),
        "Z": ((-1.0, 46.0), [(6.5, 0.0)] * 2 + [(3.0, -1.0)] * 8),
        "H": ((-1.0, 15.0), [(5.5, 0.5)] * 10),
        "Y": ((-1.0, 40.0), [(6.0, -0.5)] * 3 + [(6.5, -1.5)] * 7),
    }
    for i, dy in enumerate((-4.0, -2.0, 0.0, 2.0, 4.0)):
        offense[f"OL{i + 1}"] = ((-0.8, mid + dy), [(-0.8, 0.0)] * 2 + [(0.0, 0.0)] * 8)
    defense = {
        "D1": ((7.0, 9.0), "X"), "D2": ((7.0, 45.0), "Z"), "D3": ((5.0, 16.5), "H"), "D4": ((5.0, 38.0), "Y"),
        "D5": ((14.0, mid), None), "D6": ((4.5, mid - 3.0), "RB"), "D7": ((4.5, mid + 3.0), None),
    }
    for i, dy in enumerate((-3.0, -1.0, 1.0, 3.0)):
        defense[f"DL{i + 1}"] = ((1.0, mid + dy), "QB")
    role = {"QB": "QB", "RB": "REC", "X": "REC", "Z": "REC", "H": "REC", "Y": "REC"}

    def offense_at(t: float) -> dict:
        out = {}
        for k, ((dx, y), route) in offense.items():
            x, yy = los + dx, y
            s = 0.0
            while t > 0 and s < t:
                step = min(1.0, t - s)
                vx, vy = route[min(int(s), len(route) - 1)]
                x, yy, s = x + vx * step, yy + vy * step, s + step
            out[k] = (x, yy)
        return out

    frames = []
    ids = {k: i for i, k in enumerate(list(offense) + list(defense))}
    for t in np.arange(-BEFORE, 4.5 + 1e-6, 1 / HZ):
        off = offense_at(t)
        people = []
        for k, (x, y) in off.items():
            people.append([ids[k], _r(x + rng.normal(0, 0.05)), _r(y + rng.normal(0, 0.05)), 0,
                           role.get(k, "OL"), k if k in role else "", 0])
        for k, ((dx, y), man) in defense.items():
            x0, y0 = los + dx, y
            if t <= 0:
                x, yy = x0, y0
            elif k.startswith("DL"):
                qx, qy = off["QB"]
                f = min(1.0, t / 3.5)
                x, yy = x0 + (qx + 1.5 - x0) * f * 0.8, y0 + (qy - y0) * f * 0.3
            elif man and man != "H":
                tx, ty = off[man]
                lag = 1.2 + 0.4 * t
                x, yy = tx + lag, ty + (0.8 if man in ("X", "RB") else -0.8)
            else:                                    # zone: drop to a spot and drift to the ball
                x, yy = x0 + min(t, 2.0) * 2.5, y0 + (mid - y0) * min(t, 3.0) * 0.1
            people.append([ids[k], _r(x + rng.normal(0, 0.05)), _r(yy + rng.normal(0, 0.05)), 1,
                           "DL" if k.startswith("DL") else "DEF", k, 0])
        frames.append({"t": _r(t), "p": people})
    value = []
    for t in np.arange(0.5, 4.5, 0.1):
        open_h = 1 / (1 + math.exp(-(t - 2.4) * 3))
        v = 4.0 + 7.5 * open_h - 1.5 * max(0.0, t - 3.4)
        value.append([_r(t), _r(v), "H" if open_h > 0.5 else "Y", _r(0.55 + 0.3 * open_h), _r(5.0 + 0.4 * t)])
    return {
        "id": "sample",
        "synthetic": True,
        "source": "made up for the demo: not from a game",
        "info": {"play": "Sample play  2nd & 8", "down": 2, "distance": 8, "offense": "Blue", "defense": "Orange",
                 "play_type": "pass", "result": "to H, 14 yd (made up)", "offense_look": "Shotgun, 2 x 2, 1 back",
                 "defense_look": "Single high, 7 in the box", "personnel": "11 personnel", "coverage_read": "Zone, Cover 3",
                 "rushers": 4},
        "colors": {"offense": "#54a6ff", "defense": "#ff8052"},
        "los": los, "to_gain": los + 8,
        "value": value,
        "peak": {"t": 3.0, "value": max(v[1] for v in value), "best": "H"},
        "throw": {"target": "H", "thrown_at": 3.0, "arrived_at": 3.9, "rank": 1, "of": 5, "firm": True},
        "frames": frames,
    }


def write_play(play: dict, out: Path) -> dict:
    (out / "plays").mkdir(parents=True, exist_ok=True)
    (out / "plays" / f"{play['id']}.json").write_text(json.dumps(play, separators=(",", ":")))
    i = play["info"]
    return {"id": play["id"], "synthetic": play["synthetic"], "play": i.get("play", ""), "result": i.get("result", ""),
            "type": i.get("play_type", ""), "offense": i.get("offense", ""), "defense": i.get("defense", "")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="outputs/v14", help="folder with the run's <clip>.csv and <clip>.plays.json")
    ap.add_argument("--plays", help="file of `clip shot` lines to export")
    ap.add_argument("--sample", action="store_true", help="write the synthetic sample play")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    index = []
    if a.sample or not a.plays:
        index.append(write_play(synthetic_play(), out))
    if a.plays:
        from nfl_intel.schema import read_csv

        wanted: dict[str, list[int]] = {}
        for line in Path(a.plays).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                clip, shot = line.split()
                wanted.setdefault(clip, []).append(int(shot))
        runs = Path(a.runs)
        for clip, shots in wanted.items():
            logs = {p["shot"]: p for p in json.loads((runs / f"{clip}.plays.json").read_text())}
            frames: dict[int, list] = {s: [] for s in shots}
            for f in read_csv(runs / f"{clip}.csv"):
                if f.shot in frames:
                    frames[f.shot].append(f)
            for shot in shots:
                play = export_play(frames[shot], logs[shot], clip)
                index.append(write_play(play, out))
                print(f"{play['id']}: {play['info'].get('play')}  {len(play['frames'])} moments")
    results = ROOT / "docs" / "results" / "models.json"
    if results.exists():
        shutil.copy(results, out / "models.json")
    (out / "index.json").write_text(json.dumps({"plays": index}, indent=1))
    print(f"{len(index)} plays -> {out}")


if __name__ == "__main__":
    main()
