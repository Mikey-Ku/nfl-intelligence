"""Write the film pipeline's measured results to docs/results/tracking.json: tracking against the
hand-labelled plays, the play reads against FTN charting, and how fast the runs went.

Three sources, all already on disk after `nfl run` and `nfl truth` (none of them committed: the
film and anything made from it stay on the machine; this file is the committed record):

  1. `nfl eval` on each hand-labelled play: `<runs>/<clip>.csv` against `<truth>/<clip>.<shot>.csv`.
     Position error, recall, precision, identity changes and MOTA (multi-object tracking accuracy).
     With a run of the stock detector on disk, the same plays scored with it as the baseline.
  2. `nfl plays-check` on the runs' play logs (`<runs>/*.plays.json`) against FTN charting.
  3. Throughput: the `(N fps)` line each `nfl run` prints at the end, read from its saved log
     (`<logs>/<run>.<clip>.log`). This is the offline pipeline on a saved screen capture, every
     frame, full analysis; not the live overlay.

    uv run python scripts/tracking_results.py
    uv run python scripts/tracking_results.py --root ../NFL-Intelligence --run v14
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "tracking.json"
NEW_GAME = "live-06"            # the night game nothing was trained on

FPS_LINE = re.compile(r"(?P<clip>[\w-]+)\.mp4: (?P<frames>\d+) frames, (?P<rows>\d+) rows .*\((?P<fps>[\d.]+) fps")


def eval_play(run_csv: Path, truth_csv: Path) -> dict:
    from nfl_intel.evaluate import evaluate_files

    r = evaluate_files(run_csv, truth_csv)
    return {
        "play": truth_csv.stem,
        "game": "not trained on" if truth_csv.stem.startswith(NEW_GAME) else "built on",
        "frames": r.frames,
        "labelled_positions": r.matched + r.misses,
        "placed_positions": r.matched + r.false_positives,
        "position_error_yd": round(r.position_error, 2),
        "steady_offset_yd": [round(r.offset[0], 2), round(r.offset[1], 2)],
        "error_around_offset_yd": round(r.spread, 2),
        "recall": round(r.recall, 4),
        "precision": round(r.precision, 4),
        "false_positives": r.false_positives,
        "id_switches": r.id_switches,
        "share_named": round(r.named, 3),
        "mota": round(r.mota, 3),
    }


def hand_labelled(runs: Path, truth: Path) -> dict:
    plays = []
    for t in sorted(truth.glob("*.csv")):
        run = runs / f"{t.stem.split('.')[0]}.csv"
        if run.exists():
            plays.append(eval_play(run, t))
    if not plays:
        return {}
    n = len(plays)
    labelled = sum(p["labelled_positions"] for p in plays)
    placed = sum(p["placed_positions"] for p in plays)
    found = sum(round(p["recall"] * p["labelled_positions"]) for p in plays)
    fp = sum(p["false_positives"] for p in plays)
    errs = [p["position_error_yd"] for p in plays]
    return {
        "command": "nfl eval <run csv> <truth csv>, once per play",
        "what_is_compared": "each tracked player against the same player clicked by hand on the film; the clicks are put "
                            "into yards by the run's own field mapping, so mapping error is not in this number",
        "baseline": "none measured on these plays; the project's target was about 1 yd",
        "plays": n,
        "frames": sum(p["frames"] for p in plays),
        "labelled_positions": labelled,
        "summary": {
            "position_error_yd_mean_of_plays": round(sum(errs) / n, 2),
            "position_error_yd_range": [min(errs), max(errs)],
            "error_around_offset_yd_mean_of_plays": round(sum(p["error_around_offset_yd"] for p in plays) / n, 2),
            "recall_pooled": round(found / labelled, 4),
            "placed_positions": placed,
            "placed_not_players": fp,
            "mota_range": [min(p["mota"] for p in plays), max(p["mota"] for p in plays)],
            "id_switches_mean_of_plays": round(sum(p["id_switches"] for p in plays) / n, 1),
            "id_switches_range": [min(p["id_switches"] for p in plays), max(p["id_switches"] for p in plays)],
        },
        "by_play": plays,
    }


def detector_baseline(outputs: Path, truth: Path, stock: str, tuned: str) -> dict:
    """The same hand-labelled plays scored on two runs of the same code that differ only in the
    detector weights: stock COCO against fine-tuned. Plays where either run placed nobody (the
    field did not lock) are left out, so both sides cover the same plays."""
    pairs = []
    for t in sorted(truth.glob("*.csv")):
        clip = t.stem.split(".")[0]
        a, b = outputs / stock / f"{clip}.csv", outputs / tuned / f"{clip}.csv"
        if a.exists() and b.exists():
            s, f = eval_play(a, t), eval_play(b, t)
            if s["placed_positions"] and f["placed_positions"]:
                pairs.append((s, f))
    if not pairs:
        return {}

    def side(rows: list[dict]) -> dict:
        labelled = sum(p["labelled_positions"] for p in rows)
        return {"recall_pooled": round(sum(round(p["recall"] * p["labelled_positions"]) for p in rows) / labelled, 4),
                "recall_by_play": [p["recall"] for p in rows],
                "mota_by_play": [p["mota"] for p in rows]}

    return {
        "command": f"nfl eval outputs/{stock}/<clip>.csv and outputs/{tuned}/<clip>.csv against each truth file",
        "what_is_compared": "players found on the hand-labelled plays with the stock detector (the baseline) and the "
                            "fine-tuned one, same code otherwise. These runs predate the field-width fix, so their yard "
                            "errors are not comparable with the main table and are left out.",
        "plays": [s["play"] for s, _ in pairs],
        "labelled_positions": sum(s["labelled_positions"] for s, _ in pairs),
        "stock": side([s for s, _ in pairs]),
        "fine_tuned": side([f for _, f in pairs]),
    }


def charting(runs: Path) -> dict:
    from nfl_intel.plays_check import mark

    logs = sorted(runs.glob("*.plays.json"))
    if not logs:
        return {}
    by_game: dict[str, list] = {"built on": [], "not trained on": []}
    for log in logs:
        by_game["not trained on" if log.name.startswith(NEW_GAME) else "built on"] += json.loads(log.read_text())

    def counts(plays: list) -> dict:
        c = mark(plays)
        out = {k: c[k] for k in sorted(c)}
        worked = [p for p in plays if p.get("play_type") in ("pass", "run")]
        if worked:
            out["players named by number, a play"] = round(sum(len(p.get("numbers") or {}) for p in worked) / len(worked), 1)
        return out

    return {
        "command": "nfl plays-check <run>/*.plays.json",
        "what_is_compared": "what the film analysis decided about each run or pass against FTN's charting of the same play",
        "logs": [log.name for log in logs],
        "total": counts([p for v in by_game.values() for p in v]),
        "by_game": {k: counts(v) for k, v in by_game.items()},
    }


def throughput(logs: Path, run: str, clips: Path) -> dict:
    rows = []
    for log in sorted(logs.glob(f"{run}.*.log")):
        m = next((m for line in log.read_text().splitlines() if (m := FPS_LINE.search(line))), None)
        if not m:
            continue
        row = {"clip": m["clip"], "frames": int(m["frames"]), "tracked_rows": int(m["rows"]), "fps": float(m["fps"]),
               "log": log.name, "logged": datetime.fromtimestamp(log.stat().st_mtime).strftime("%Y-%m-%d")}
        video = clips / f"{m['clip']}.mp4"
        if video.exists():
            import cv2

            v = cv2.VideoCapture(str(video))
            row["resolution"] = f"{int(v.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(v.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
            v.release()
        rows.append(row)
    if not rows:
        return {}
    busy = [r for r in rows if r["tracked_rows"] / r["frames"] >= 5]     # clips that are mostly plays, not breaks
    return {
        "command": f"nfl run data/clips/<clip>.mp4 --out outputs/{run}/<clip>.csv; the fps it prints at the end",
        "what_is_measured": "frames processed per second of wall time by the offline pipeline (decode, detect, track, map "
                            "the field, analysis) on a saved screen capture, every frame, on an Apple M5. "
                            "Not the live overlay, which reads the screen instead of a file.",
        "machine": "Apple M5, PyTorch on MPS",
        "clips_mostly_plays_fps_range": [min(r["fps"] for r in busy), max(r["fps"] for r in busy)] if busy else None,
        "by_clip": rows,
        "note": "A clip that is mostly breaks between plays has few players to track and runs faster "
                "(fewer than 5 tracked rows a frame is counted as such and left out of the range).",
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT), help="checkout holding outputs/ and data/ (both local, never committed)")
    ap.add_argument("--run", default="v14", help="the run folder under outputs/ to score")
    ap.add_argument("--stock-run", default="v5-stock", help="a run with the stock detector, for the baseline")
    ap.add_argument("--tuned-run", default="v5", help="the same code with the fine-tuned detector")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)

    root = Path(a.root)
    runs = root / "outputs" / a.run
    doc = {
        "about": "The film pipeline measured against outside references: hand-clicked positions, FTN charting, and run "
                 "logs for speed. The film and the runs stay on the machine; written by scripts/tracking_results.py.",
        "run": f"outputs/{a.run}",
        "hand_labelled": hand_labelled(runs, root / "data" / "truth"),
        "detector_baseline": detector_baseline(root / "outputs", root / "data" / "truth", a.stock_run, a.tuned_run),
        "charting": charting(runs),
        "throughput": throughput(root / "outputs", a.run, root / "data" / "clips"),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")

    h, c, s = doc["hand_labelled"], doc["charting"], doc["throughput"]
    if h:
        m = h["summary"]
        print(f"{h['plays']} hand-labelled plays, {h['labelled_positions']:,} positions: error {m['position_error_yd_mean_of_plays']} yd "
              f"mean of plays ({m['position_error_yd_range'][0]} to {m['position_error_yd_range'][1]}), "
              f"recall {m['recall_pooled']:.1%}, {m['placed_not_players']} of {m['placed_positions']:,} placed not players, "
              f"MOTA {m['mota_range'][0]} to {m['mota_range'][1]}")
    b = doc["detector_baseline"]
    if b:
        print(f"players found on {len(b['plays'])} plays ({b['labelled_positions']:,} positions): stock {b['stock']['recall_pooled']:.1%}, "
              f"fine-tuned {b['fine_tuned']['recall_pooled']:.1%}")
    if c:
        t = c["total"]
        print(f"charting: quarterback named {t['quarterback named']} of {t['plays']}, passes valued {t['passes valued']} of {t['passes']}")
    if s:
        print("throughput: " + ", ".join(f"{r['clip']} {r['fps']} fps" for r in s["by_clip"]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
