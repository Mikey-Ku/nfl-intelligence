"""Build the README's pictures from the clips, with the current drawing code.

  docs/media/film.gif    eight seconds of film beside the top-down view (the one piece of
                         footage in the repository, by decision: nothing else from the film)
  docs/media/play.gif    the same play top-down with the panel (drawn from tracking, no film)

Run from the project root:  uv run python scripts/make_readme_media.py
Needs data/clips/live-02.mp4 and, for the pictures in the README, the fine-tuned detector.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nfl_intel import style                                     # noqa: E402
from nfl_intel.capture import VideoSource                       # noqa: E402
from nfl_intel.cli import _build_live, film_rect                # noqa: E402
from nfl_intel.draw import annotate                             # noqa: E402
from nfl_intel.panel import qimage_to_bgr, render_panel         # noqa: E402
from nfl_intel.topdown import compose, draw_topdown, rounded, view_for   # noqa: E402

CLIP = "data/clips/live-02.mp4"
FILM_PLAY = (230.5, 236.6, 244.6)      # CLE 2nd & 10 at 09:26: the shot's cut, then eight seconds from just before the snap


def frames(args, start: float, stop: float):
    """Each frame of the window with the tracker's read of it, from the shot's cut on."""
    from argparse import Namespace

    model = Namespace(calib=None, weights=args.weights, device=None, conf=0.3, imgsz=1280, tracker="botsort", tiles=1,
                      no_analysis=False, no_play_lookup=False, no_hints=False, value_model=None, coverage_model=None)
    src = VideoSource(args.clip, start=start, stop=stop)
    tracker, stats = _build_live(model, fps=src.fps)
    for idx, t, frame in src:
        res = tracker.process(frame, idx, t)
        snap = stats.update(res, tracker.field.bbox if tracker.field is not None else None)
        yield t, frame, res, snap, tracker


def topdown_with_panel(analysis, snap, trails, height: int = 720) -> np.ndarray:
    field = rounded(draw_topdown(view_for(analysis, height), analysis, trails))
    panel = np.full((height, 450, 3), style.bgr(style.PAGE), np.uint8)
    drawn = qimage_to_bgr(render_panel(snap, int(450 / 1.4), int(height / 1.4), dpr=1.4), background=style.bgr(style.PAGE))
    panel[: drawn.shape[0], : drawn.shape[1]] = drawn[:height, :450]
    return compose(field, panel)


def film_beside_topdown(frame, res, tracker, trails, height: int = 540) -> np.ndarray | None:
    a = tracker.analysis
    if a.anchor is None or not a.players:
        return None
    registrar = tracker.registrar
    grid = (registrar.H, registrar.rect) if registrar.locked and registrar.rect is not None else None
    film = annotate(frame, res, offense_team=a.anchor.offense_team, grid=grid,
                    best=a.best.label if a.best is not None else None, caption=False, ui=1.5)
    rect = film_rect(frame, tracker)
    if rect is not None:
        film = film[rect[1] : rect[3], rect[0] : rect[2]]
    film = cv2.resize(film, (int(film.shape[1] * height / film.shape[0]), height), interpolation=cv2.INTER_AREA)
    top = draw_topdown(view_for(a, height, ui=1.7), a, trails)
    return compose(np.hstack([rounded(film), np.full((height, 16, 3), style.bgr(style.PAGE), np.uint8), rounded(top)]), None)


def write_gif(pictures: list[np.ndarray], path: Path, width: int, fps: float, colors: int = 128) -> None:
    from PIL import Image

    out = []
    for img in pictures:
        h = int(img.shape[0] * width / img.shape[1])
        small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        out.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    # one palette for every frame (no flicker), taken from frames across the clip plus a swatch of
    # the drawing's own colours, so the yellow line and the best-throw green survive the 8-bit palette
    picks = out[:: max(1, len(out) // 6)]
    swatch = Image.new("RGB", (width, 60))
    keys = [style.OFFENSE, style.DEFENSE, style.BEST, style.TO_GAIN, style.LOS, style.TURF, style.PAGE, style.TEXT, style.MUTED]
    for i, rgb in enumerate(keys):
        swatch.paste(rgb, (i * width // len(keys), 0, (i + 1) * width // len(keys), 60))
    sheet = Image.new("RGB", (width, sum(im.height for im in picks) + 60 * 3))
    y = 0
    for im in picks:
        sheet.paste(im, (0, y))
        y += im.height
    for _ in range(3):
        sheet.paste(swatch, (0, y))
        y += 60
    palette = sheet.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    gif = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in out]
    gif[0].save(path, save_all=True, append_images=gif[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"wrote {path}  {len(gif)} frames  {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])     # noqa: F841  (the drawing uses Qt)
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=CLIP)
    ap.add_argument("--weights", default="runs/detect/nfl/weights/best.pt")
    ap.add_argument("--out-dir", default="docs/media")
    ap.add_argument("--fps", type=float, default=10.0, help="frames a second in the GIFs")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cut, start, stop = FILM_PLAY
    film, play, next_t = [], [], start
    trails_film, trails_play = {}, {}
    for t, frame, res, snap, tracker in frames(args, cut, stop):
        if t < start - 1.5:
            continue
        side = film_beside_topdown(frame, res, tracker, trails_film)          # trails gather at every frame
        top = topdown_with_panel(tracker.analysis, snap, trails_play) if tracker.analysis.anchor is not None and tracker.analysis.players else None
        if t >= start and t >= next_t and side is not None and top is not None:
            film.append(side)
            play.append(top)
            next_t += 1.0 / args.fps
    write_gif(film, out / "film.gif", 960, args.fps, colors=96)
    write_gif(play, out / "play.gif", 820, args.fps)


if __name__ == "__main__":
    main()
