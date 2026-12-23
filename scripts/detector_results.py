"""Score the stock and the fine-tuned detector on the held-out hand-corrected frames and write
docs/results/detector.json.

The frames, labels and weights stay on the machine (the frames are NFL Pro film; the weights
are made from them). This reads them where `nfl train` left them:

  <root>/data/labels/val.txt        the held-out frames, one image path a line
  <root>/data/labels/labels/*.txt   YOLO labels: class (0 player, 1 referee), centre and size, 0 to 1
  <root>/yolo11s.pt                 stock COCO weights (keeps `person`)
  <root>/runs/detect/nfl/weights/best.pt   fine-tuned weights (keep `player`, drop `referee`)

Each weight file runs through `PlayerDetector` with the pipeline's own settings (confidence
0.3, 1280 px, one tile), so a box here is a box the tracker would get. Kept boxes are paired
one to one with labelled players by intersection over union (IoU), best pairs first, at
IoU >= 0.5. Then:

  players found        paired players / labelled players            (recall)
  boxes that are players  paired boxes / kept boxes                 (precision)
  boxes on an official  unpaired kept boxes with IoU >= 0.5 to a labelled referee

    uv run python scripts/detector_results.py --root ../NFL-Intelligence
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "detector.json"
IOU = 0.5


def read_labels(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Players and referees as (n, 4) pixel boxes x1, y1, x2, y2."""
    players, refs = [], []
    if path.exists():
        for line in path.read_text().split("\n"):
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
            (players if c == 0 else refs).append(box)
    return np.array(players, dtype=float).reshape(-1, 4), np.array(refs, dtype=float).reshape(-1, 4)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of (n, 4) and (m, 4) boxes."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def pair(boxes: np.ndarray, truth: np.ndarray, threshold: float = IOU) -> list[tuple[int, int]]:
    """One-to-one pairs (box, truth), highest IoU first, each at or above the threshold."""
    m = iou(boxes, truth)
    pairs, used_b, used_t = [], set(), set()
    for k in np.argsort(-m, axis=None):
        i, j = divmod(int(k), m.shape[1])
        if m[i, j] < threshold:
            break
        if i in used_b or j in used_t:
            continue
        pairs.append((i, j))
        used_b.add(i)
        used_t.add(j)
    return pairs


def score_frame(boxes: np.ndarray, players: np.ndarray, refs: np.ndarray) -> dict:
    pairs = pair(boxes, players)
    unpaired = np.array([i for i in range(len(boxes)) if i not in {p[0] for p in pairs}], dtype=int)
    on_refs = len(pair(boxes[unpaired], refs)) if len(unpaired) else 0
    return {"players": len(players), "found": len(pairs), "kept": len(boxes), "on_officials": on_refs}


def score(weights: Path, frames: list[Path], labels: Path) -> dict:
    import cv2

    from nfl_intel.detect import PlayerDetector

    det = PlayerDetector(str(weights))
    total = {"players": 0, "found": 0, "kept": 0, "on_officials": 0}
    for f in frames:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        players, refs = read_labels(labels / f"{f.stem}.txt", w, h)
        s = score_frame(np.asarray(det(img).xyxy, dtype=float).reshape(-1, 4), players, refs)
        for k in total:
            total[k] += s[k]
    return {
        "weights": weights.name if weights.parent.name != "weights" else "/".join(weights.parts[-4:]),
        "kept_class": [det.model.names[c] for c in det.classes] if det.classes else "all",
        "players_found": round(total["found"] / total["players"], 4),
        "boxes_that_are_players": round(total["found"] / total["kept"], 4) if total["kept"] else None,
        "boxes_on_an_official": total["on_officials"],
        **total,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT), help="checkout holding data/labels, yolo11s.pt and runs/ (local only)")
    ap.add_argument("--stock", default=None, help="stock weights (default <root>/yolo11s.pt)")
    ap.add_argument("--tuned", default=None, help="fine-tuned weights (default <root>/runs/detect/nfl/weights/best.pt)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)

    root = Path(a.root)
    data = root / "data" / "labels"
    frames = [Path(p) for p in (data / "val.txt").read_text().split() if p]
    frames = [f if f.is_absolute() else data / f for f in frames]
    train = [p for p in (data / "train.txt").read_text().split() if p]
    stock = Path(a.stock) if a.stock else root / "yolo11s.pt"
    tuned = Path(a.tuned) if a.tuned else root / "runs" / "detect" / "nfl" / "weights" / "best.pt"

    n_refs = 0
    n_players = 0
    for f in frames:
        lab = data / "labels" / f"{f.stem}.txt"
        rows = [line.split()[0] for line in lab.read_text().split("\n") if line.strip()] if lab.exists() else []
        n_players += rows.count("0")
        n_refs += rows.count("1")

    results = [{"detector": "stock", **score(stock, frames, data / "labels")},
               {"detector": "fine-tuned", **score(tuned, frames, data / "labels")}]
    doc = {
        "about": "The stock and the fine-tuned YOLO11 detector on the held-out hand-corrected frames. Written by "
                 "scripts/detector_results.py; the frames, labels and weights stay on the machine.",
        "held_out_frames": len(frames),
        "training_frames": len(train),
        "labelled_players": n_players,
        "labelled_referees": n_refs,
        "held_out_from": "the same two games as the training frames (live-01 to live-04 clips), so a new game will show less",
        "settings": {"confidence": 0.3, "image_size": 1280, "tiles": 1, "pairing": f"one to one, best IoU first, IoU >= {IOU}"},
        "baseline": "the stock COCO weights, keeping the person class",
        "results": results,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"{len(frames)} held-out frames, {n_players:,} labelled players, {n_refs} referees")
    print("| | stock | fine-tuned |\n|---|---|---|")
    print(f"| players found | {results[0]['players_found']:.1%} | {results[1]['players_found']:.1%} |")
    print(f"| kept boxes that are players | {results[0]['boxes_that_are_players']:.1%} | {results[1]['boxes_that_are_players']:.1%} |")
    print(f"| boxes on an official | {results[0]['boxes_on_an_official']} | {results[1]['boxes_on_an_official']} |")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
