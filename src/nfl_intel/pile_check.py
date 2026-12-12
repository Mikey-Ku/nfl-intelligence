"""Two checks on identity through piles that need no hand labels (`nfl pile-check`).

The five hand-labelled plays can't show whether players keep their identities through a pile,
because the labels trade players in a crowd themselves. These two checks need only a run's
tracking CSV and play log, and the film for the first:

    numbers   the jersey number read on the film in the second before a slot goes into a pile,
              against the one read in the second after it comes out. A different number means
              the slot came out on another man. The same comparison on two clear windows of one
              slot with no pile anywhere near says how often the reader disagrees with itself.
              (The run's own names can't be used: a slot's name is voted over the whole play, so
              it cannot change at a pile by construction.)
    speed     how fast a slot would have to move to get from where it went into a pile to where it
              came out, and its fastest quarter-second around the exit. Over FAST yards a second
              no player runs, so a slot that needs it has changed men. The same quarter-second
              speeds away from piles give the noise floor.

Both look at the play after the snap, on frames tied to the real field.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .schema import read_csv

FAST = 11.0          # yd/s: faster than any player runs (about 22.5 mph)
WINDOW = 0.25        # s: speeds are measured over at least this long, so a jittery foot point isn't a sprint
MAX_GAP = 0.6        # s: a window this long without a sighting is not measured
AROUND_EXIT = 0.5    # s after the exit that still belongs to the passage
BEFORE_SNAP = 1.5    # s of the line-up kept: the clearest look at each player's number
READ_SPAN = 1.0      # s of film read on each side of a pile for his number
CONTROL_GAP = 1.5    # s between the two control windows, with no pile on either side or between
MIN_SCORE, MIN_RATIO = 2.5, 2.0    # "sure": a number read on the same terms as jersey.assign
LEVELS = ("sure", "any")            # "any": the strongest number over the window's confident frames


@dataclass
class Passage:
    slot: int
    t_in: float          # last time seen clear before the pile
    t_out: float         # first time seen clear after it
    xy_in: tuple[float, float]
    xy_out: tuple[float, float]


@dataclass
class Window:
    """A stretch of one slot's film to read his number on: frame index -> box."""
    boxes: dict[int, tuple] = field(default_factory=dict)


def read_window(tr: dict, t0: float, t1: float) -> Window:
    """The slot's clear (not in a pile) boxes between t0 and t1."""
    w = Window()
    for k in np.nonzero((tr["t"] >= t0) & (tr["t"] <= t1) & ~tr["pile"])[0]:
        w.boxes[tr["frame"][k]] = tr["box"][k]
    return w


def number_of(score: np.ndarray | None, level: str = "sure") -> int | None:
    """The number a window's summed confident reads settle on, or None. "sure" asks what
    jersey.assign asks (a score of MIN_SCORE, MIN_RATIO times the runner-up); "any" takes the
    strongest number whenever one frame was confident."""
    if score is None:
        return None
    order = np.argsort(score)[::-1]
    if level == "any":
        return int(order[0])
    best, second = float(score[order[0]]), float(score[order[1]])
    return int(order[0]) if best >= MIN_SCORE and best >= MIN_RATIO * second else None


def read_numbers(windows: dict, frames, reader, min_conf: float = 0.6) -> dict:
    """Sum the reader's sure reads over each window. `windows`: key -> Window; `frames`:
    (frame index, image) in order; `reader`: jersey.NumberReader (or anything with .read).
    Returns key -> (100,) summed probabilities, for the windows with any sure read."""
    wanted: dict[int, list] = defaultdict(list)
    for key, w in windows.items():
        for idx, box in w.boxes.items():
            wanted[idx].append((key, box))
    score: dict = {}
    last = max(wanted) if wanted else -1
    for idx, image in frames:
        if idx > last:
            break
        if idx not in wanted:
            continue
        keys, boxes = zip(*wanted[idx])
        kept, probs, _ = reader.read(image, list(boxes))
        for i, p in zip(kept, probs):
            if float(p.max()) >= min_conf:
                score[keys[i]] = score.get(keys[i], np.zeros(100)) + p
    return score


def film_windows(frames, log: dict, clip: str, span: float = READ_SPAN) -> tuple[dict, dict]:
    """The windows to read for one play: before and after each pile passage, keyed
    (clip, shot, slot, t_in, "in"/"out"); and two clear windows CONTROL_GAP apart for each
    slot that has them, keyed (clip, shot, slot, "a"/"b"), to measure how often the reader
    disagrees with itself when nothing has happened."""
    snap = float(log["snap"])
    tracks = _tracks(frames, snap)
    after = _after(tracks, snap)
    shot = int(log["shot"])
    passage_w, control_w = {}, {}
    for p in passages(after):
        tr = tracks[p.slot]
        passage_w[(clip, shot, p.slot, p.t_in, "in")] = read_window(tr, p.t_in - span, p.t_in)
        passage_w[(clip, shot, p.slot, p.t_in, "out")] = read_window(tr, p.t_out, p.t_out + span)
    for slot, tr in tracks.items():
        if not len(tr["t"]):
            continue
        t0 = float(tr["t"][0])
        end = t0 + 2 * span + CONTROL_GAP
        if tr["t"][-1] < end or tr["pile"][(tr["t"] >= t0) & (tr["t"] <= end)].any():
            continue
        control_w[(clip, shot, slot, "a")] = read_window(tr, t0, t0 + span)
        control_w[(clip, shot, slot, "b")] = read_window(tr, t0 + span + CONTROL_GAP, end)
    return passage_w, control_w


def compare(score: dict, keys: list[tuple], level: str = "sure") -> dict:
    """For pairs of windows: both read and the same, both read and different, one read, neither."""
    out = {"same": 0, "different": 0, "one_side": 0, "neither": 0}
    for a, b in keys:
        na, nb = number_of(score.get(a), level), number_of(score.get(b), level)
        if na is not None and nb is not None:
            out["same" if na == nb else "different"] += 1
        elif na is not None or nb is not None:
            out["one_side"] += 1
        else:
            out["neither"] += 1
    return out


@dataclass
class PlayCheck:
    clip: str
    shot: int
    passages: list[Passage] = field(default_factory=list)
    through_speed: list[float] = field(default_factory=list)     # entry to exit, yd/s, one per passage
    exit_speed: list[float] = field(default_factory=list)        # fastest quarter-second around each exit
    open_speed: list[float] = field(default_factory=list)        # every quarter-second away from piles


def _tracks(frames, snap: float) -> dict[int, dict]:
    """Every slot from BEFORE_SNAP before the snap: times, positions, in a pile or not, frame
    and box, in time order."""
    out: dict[int, dict] = defaultdict(lambda: {"t": [], "xy": [], "pile": [], "frame": [], "box": []})
    for f in frames:
        if not f.anchored or f.t < snap - BEFORE_SNAP:
            continue
        for p in f.players:
            if p.slot is None or p.field_yd is None or p.role in (None, "OFF"):
                continue
            tr = out[p.slot]
            tr["t"].append(f.t)
            tr["xy"].append(p.field_yd)
            tr["pile"].append(bool(p.pile))
            tr["frame"].append(f.frame)
            tr["box"].append(p.box)
    for tr in out.values():
        order = np.argsort(tr["t"])
        tr["t"] = np.asarray(tr["t"])[order]
        tr["xy"] = np.asarray(tr["xy"], dtype=float)[order]
        tr["pile"] = np.asarray(tr["pile"])[order]
        tr["frame"] = [tr["frame"][i] for i in order]
        tr["box"] = [tr["box"][i] for i in order]
    return dict(out)


def passages(tracks: dict[int, dict]) -> list[Passage]:
    """Each time a slot goes into a pile and comes out again, seen clear on both sides."""
    out = []
    for slot, tr in tracks.items():
        pile, n = tr["pile"], len(tr["t"])
        i = 0
        while i < n:
            if not pile[i]:
                i += 1
                continue
            j = i
            while j < n and pile[j]:
                j += 1
            if i > 0 and j < n:                      # clear before and after: a passage, not a play ending in a pile
                out.append(Passage(slot, float(tr["t"][i - 1]), float(tr["t"][j]), tuple(tr["xy"][i - 1]), tuple(tr["xy"][j])))
            i = j
    return out


def window_speeds(t: np.ndarray, xy: np.ndarray, keep: np.ndarray | None = None) -> list[float]:
    """Speed over each window of at least WINDOW seconds (and at most MAX_GAP), yd/s, from
    every sighting where `keep` is true."""
    out = []
    j = 0
    for i in range(len(t)):
        if keep is not None and not keep[i]:
            continue
        j = max(j, i + 1)
        while j < len(t) and t[j] - t[i] < WINDOW:
            j += 1
        if j >= len(t):
            break
        dt = t[j] - t[i]
        if dt <= MAX_GAP:
            out.append(float(np.linalg.norm(xy[j] - xy[i]) / dt))
    return out


def _after(tracks: dict[int, dict], t0: float) -> dict[int, dict]:
    """The same tracks from t0 on."""
    out = {}
    for slot, tr in tracks.items():
        k = tr["t"] >= t0
        if k.any():
            idx = np.nonzero(k)[0]
            out[slot] = {key: (v[k] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for key, v in tr.items()}
    return out


def check_play(frames, log: dict, clip: str) -> PlayCheck:
    tracks = _after(_tracks(frames, float(log["snap"])), float(log["snap"]))
    out = PlayCheck(clip, int(log["shot"]))
    out.passages = passages(tracks)
    near = {slot: np.zeros(len(tr["t"]), dtype=bool) for slot, tr in tracks.items()}
    for p in out.passages:
        tr = tracks[p.slot]
        dt = p.t_out - p.t_in
        if dt > 0:
            out.through_speed.append(float(np.hypot(p.xy_out[0] - p.xy_in[0], p.xy_out[1] - p.xy_in[1]) / dt))
        span = (tr["t"] >= p.t_in - WINDOW) & (tr["t"] <= p.t_out + AROUND_EXIT)
        near[p.slot] |= span
        speeds = window_speeds(tr["t"], tr["xy"], keep=span)
        if speeds:
            out.exit_speed.append(max(speeds))
    for slot, tr in tracks.items():
        clear = ~tr["pile"] & ~near[slot]
        out.open_speed += window_speeds(tr["t"], tr["xy"], keep=clear)
    return out


def check_run(csv_path: str | Path, plays_path: str | Path | None = None) -> list[PlayCheck]:
    csv_path = Path(csv_path)
    plays_path = Path(plays_path) if plays_path else csv_path.with_suffix("").with_suffix(".plays.json")
    logs = {p["shot"]: p for p in json.loads(plays_path.read_text())
            if p.get("matched") and p.get("play_type") in ("pass", "run") and p.get("snap") is not None}
    by_shot = defaultdict(list)
    for f in read_csv(csv_path):
        if f.shot in logs:
            by_shot[f.shot].append(f)
    return [check_play(by_shot[s], logs[s], csv_path.stem) for s in sorted(logs) if by_shot.get(s)]


def video_frames(path: str | Path, wanted: set[int]):
    """(index, image) for the wanted frames of a video, in order; the rest are skipped undecoded."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    last = max(wanted) if wanted else -1
    idx = 0
    try:
        while idx <= last and cap.grab():
            if idx in wanted:
                ok, image = cap.retrieve()
                if ok:
                    yield idx, image
            idx += 1
    finally:
        cap.release()


def film_check(csvs, film: str | Path, reader, span: float = READ_SPAN) -> dict:
    """Numbers read on the film before and after every pile passage, against the same reads on
    two clear windows of one slot with nothing in between (how often the reader alone disagrees)."""
    blank = {"same": 0, "different": 0, "one_side": 0, "neither": 0}
    across = {lv: dict(blank) for lv in LEVELS}
    control = {lv: dict(blank) for lv in LEVELS}
    by_role: dict[str, dict] = {lv: {} for lv in LEVELS}
    for csv_path in csvs:
        csv_path = Path(csv_path)
        video = Path(film) / f"{csv_path.stem}.mp4"
        if not video.exists():
            print(f"  {csv_path.stem}: no film at {video}, skipped")
            continue
        logs = {p["shot"]: p for p in json.loads(csv_path.with_suffix("").with_suffix(".plays.json").read_text())
                if p.get("matched") and p.get("play_type") in ("pass", "run") and p.get("snap") is not None}
        by_shot = defaultdict(list)
        for f in read_csv(csv_path):
            if f.shot in logs:
                by_shot[f.shot].append(f)
        windows, pairs, cpairs, role = {}, [], [], {}
        for shot, frames in by_shot.items():
            pw, cw = film_windows(frames, logs[shot], csv_path.stem, span)
            windows.update(pw)
            windows.update(cw)
            pairs += [(k, k[:4] + ("out",)) for k in pw if k[4] == "in"]
            cpairs += [(k, k[:3] + ("b",)) for k in cw if k[3] == "a"]
            for f in frames:
                for pl in f.players:
                    if pl.slot is not None and pl.role:
                        role[(csv_path.stem, shot, pl.slot)] = pl.role
        wanted = {i for w in windows.values() for i in w.boxes}
        score = read_numbers(windows, video_frames(video, wanted), reader)
        for lv in LEVELS:
            got, ctrl = compare(score, pairs, lv), compare(score, cpairs, lv)
            for k in blank:
                across[lv][k] += got[k]
                control[lv][k] += ctrl[k]
            for a, b in pairs:
                r = "linemen" if role.get(a[:3]) in ("OL", "DL") else "everyone else"
                c = compare(score, [(a, b)], lv)
                d = by_role[lv].setdefault(r, dict(blank))
                for k in d:
                    d[k] += c[k]


    def rate(d):
        both = d["same"] + d["different"]
        return round(d["different"] / both, 4) if both else None

    return {"levels": {lv: {"across_a_pile": across[lv] | {"different_share_when_both_read": rate(across[lv])},
                            "no_pile": control[lv] | {"different_share_when_both_read": rate(control[lv])},
                            "p_more_different_across_a_pile": excess_p(across[lv], control[lv]),
                            "across_a_pile_by_role": {r: d | {"different_share_when_both_read": rate(d)}
                                                      for r, d in sorted(by_role[lv].items())}}
                       for lv in LEVELS},
            "read_span_s": span, "control_gap_s": CONTROL_GAP, "sure": {"min_score": MIN_SCORE, "min_ratio": MIN_RATIO}}


def excess_p(across: dict, control: dict) -> float | None:
    """One-sided Fisher exact p that reads disagree more often across a pile than with no pile."""
    if not (across["same"] + across["different"]) or not (control["same"] + control["different"]):
        return None
    from scipy.stats import fisher_exact

    table = [[across["different"], across["same"]], [control["different"], control["same"]]]
    return round(float(fisher_exact(table, alternative="greater").pvalue), 4)


def _pairs(d: dict) -> int:
    return d["same"] + d["different"] + d["one_side"] + d["neither"]


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2%}" if x < 0.01 else f"{x:.1%}"


def _share(values: list[float], above: float) -> float | None:
    return round(float(np.mean(np.asarray(values) > above)), 4) if values else None


def summarize(plays: list[PlayCheck]) -> dict:
    through = [s for p in plays for s in p.through_speed]
    exits = [s for p in plays for s in p.exit_speed]
    open_ = [s for p in plays for s in p.open_speed]
    return {
        "plays": len(plays),
        "plays_with_a_pile_passage": sum(1 for p in plays if p.passages),
        "passages": sum(len(p.passages) for p in plays),
        "speed": {
            "fast_yd_s": FAST, "window_s": WINDOW,
            "through_the_pile_over_fast": sum(1 for s in through if s > FAST), "through_the_pile_measured": len(through),
            "around_the_exit_over_fast": sum(1 for s in exits if s > FAST), "around_the_exit_measured": len(exits),
            "around_the_exit_over_fast_share": _share(exits, FAST),
            "away_from_piles_over_fast_share": _share(open_, FAST), "away_from_piles_windows": len(open_),
            "around_the_exit_median": round(float(np.median(exits)), 2) if exits else None,
            "away_from_piles_median": round(float(np.median(open_)), 2) if open_ else None,
        },
    }


def _print_film(f: dict) -> None:
    for lv, x in f["levels"].items():
        a, c = x["across_a_pile"], x["no_pile"]
        print(f"  {lv}: across a pile, read on both sides {a['same'] + a['different']} of {_pairs(a)}, "
              f"different {a['different']} ({_pct(a['different_share_when_both_read'])}); with no pile, both "
              f"{c['same'] + c['different']} of {_pairs(c)}, different {c['different']} "
              f"({_pct(c['different_share_when_both_read'])}); p = {x['p_more_different_across_a_pile']}")


def report(csvs, out: str | Path | None = None, film: str | Path | None = None, weights: str | Path | None = None,
           spans: tuple[float, ...] = (READ_SPAN,)) -> dict:
    plays = [p for c in csvs for p in check_run(c)]
    total = summarize(plays)
    by_clip = {clip: summarize([p for p in plays if p.clip == clip]) for clip in sorted({p.clip for p in plays})}
    s = total["speed"]
    print(f"{total['plays']} plays, {total['plays_with_a_pile_passage']} with a player going into a pile and out again; "
          f"{total['passages']} passages")
    print(f"  over {FAST:g} yd/s: entry to exit {s['through_the_pile_over_fast']} of {s['through_the_pile_measured']}; "
          f"fastest {WINDOW:g} s around the exit {s['around_the_exit_over_fast']} of {s['around_the_exit_measured']} "
          f"({_pct(s['around_the_exit_over_fast_share'])}) against {_pct(s['away_from_piles_over_fast_share'])} of "
          f"{s['away_from_piles_windows']:,} windows away from piles")
    for clip, c in by_clip.items():
        print(f"  {clip}: {c['plays']} plays, {c['passages']} passages, exits over {FAST:g} yd/s "
              f"{c['speed']['around_the_exit_over_fast']} of {c['speed']['around_the_exit_measured']}")
    doc = {"about": "Identity through piles, checked without hand labels: nfl pile-check (src/nfl_intel/pile_check.py).",
           "runs": [str(c) for c in csvs], "total": total, "by_clip": by_clip}
    if film is not None and weights is not None and Path(weights).exists():
        from .jersey import NumberReader

        reader = NumberReader(weights)
        doc["film"] = []
        for span in spans:
            print(f"numbers read on the film in the {span:g} s before and after each pile:")
            doc["film"].append(film_check(csvs, film, reader, span))
            _print_film(doc["film"][-1])
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(doc, indent=2) + "\n")
        print(f"-> {out}")
    return doc


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Identity through piles, checked without hand labels.")
    ap.add_argument("csvs", nargs="+", help="tracking CSVs from `nfl run`; each .plays.json sits beside its CSV")
    ap.add_argument("--out", help="write the results here (.json)")
    ap.add_argument("--film", help="folder with each run's <clip>.mp4: read numbers on the film too")
    ap.add_argument("--weights", default="models/jersey.pt", help="the number reader (with --film)")
    ap.add_argument("--span", type=float, nargs="+", default=[READ_SPAN], help="seconds of film read on each side of a pile")
    a = ap.parse_args(argv)
    report(a.csvs, a.out, a.film, a.weights, tuple(a.span))


if __name__ == "__main__":
    main()
