"""Drawing on the film: rings, name chips and piles over the players, and the small top-down minimap."""

from __future__ import annotations

import cv2
import numpy as np

from .field import draw_field, field_to_image
from .schema import FrameResult

TEAM_COLORS = {0: (0, 200, 255), 1: (255, 120, 60), None: (200, 200, 200)}  # BGR
LINE_COLORS = {"scrimmage": (255, 200, 80), "to gain": (60, 220, 255)}       # as on television: blue and yellow


PILE = (235, 235, 235)        # the colour a pile is outlined and shaded in
PILE_SPAN = 2.5               # yards: piled players this close to the next are drawn as one pile


def pile_groups(players) -> list[list]:
    """The players marked as in a pile, gathered into the piles they make."""
    from .fieldtrack import chains

    piled = [p for p in players if p.pile and p.field_yd is not None]
    if not piled:
        return []
    group = chains(np.array([p.field_yd for p in piled]), PILE_SPAN)
    groups = [[p for p, g in zip(piled, group) if g == k] for k in np.unique(group)]
    return [g for g in groups if len(g) >= 2]


def pile_outlines(players, pad: float = 4.0) -> list[tuple[tuple[float, float, float, float], list]]:
    """One rectangle in the picture round each pile, with the players in it. Piles whose
    rectangles run into each other are drawn as one."""
    found = []
    for pile in pile_groups(players):
        with_box = [p for p in pile if p.box[2] > p.box[0]]
        if with_box:
            b = np.array([p.box for p in with_box])
            found.append([b[:, 0].min() - pad, b[:, 1].min() - pad, b[:, 2].max() + pad, b[:, 3].max() + pad, with_box])
    merged = True
    while merged:
        merged = False
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                a, b = found[i], found[j]
                if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                    found[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4] + b[4]]
                    del found[j]
                    merged = True
                    break
            if merged:
                break
    return [((f[0], f[1], f[2], f[3]), f[4]) for f in found]


def team_color(team: int | None) -> tuple[int, int, int]:
    return TEAM_COLORS.get(team, TEAM_COLORS[None])


def player_label(p) -> str:
    """The most useful thing known about a player: his name in the play, else his role, else his track."""
    if p.label:
        return p.label
    if p.role and p.role != "OFF":
        return p.role
    if p.role == "OFF":
        return ""
    label = f"{p.track_id}"
    if p.field_yd is not None:
        label += f" ({p.field_yd[0]:.0f},{p.field_yd[1]:.0f})"
    return label


def _painter_on(img: np.ndarray):
    """A QPainter that draws straight into a BGR array, with the Qt objects that must outlive it."""
    from PySide6.QtGui import QImage, QPainter

    from .topdown import _app

    _app()
    q = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format.Format_BGR888)
    p = QPainter(q)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    return p, q


def _film_grid(p, H: np.ndarray, rect, u: float) -> None:
    """The field model on the film, faint: every fifth yard line and both sidelines. If the
    mapping is right they sit on the paint; drawn quietly, they say so without shouting."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QColor, QPen, QPolygonF

    from .field import FIELD_WIDTH

    Hinv = np.linalg.inv(H)
    x1, y1, x2, y2 = rect
    probe = np.array([[x1, y2], [x2, y2], [x1, (y1 + y2) / 2], [x2, (y1 + y2) / 2]], dtype=np.float64)
    corners = cv2.perspectiveTransform(probe.reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.all(np.isfinite(corners)):
        return
    lo = max(-30, int(np.floor(np.nanmin(corners[:, 0]) / 5.0)) - 2)
    hi = min(30, int(np.ceil(np.nanmax(corners[:, 0]) / 5.0)) + 2)

    def line(pts, pen):
        px = cv2.perspectiveTransform(np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        ok = np.all(np.isfinite(px), axis=1) & (np.abs(px) < 1e5).all(axis=1)
        if ok.sum() >= 2:
            p.setPen(pen)
            p.drawPolyline(QPolygonF([QPointF(float(a), float(b)) for a, b in px[ok]]))

    p.save()
    p.setClipRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
    ys = np.linspace(0.0, FIELD_WIDTH, 24)
    for k in range(lo, hi + 1):
        line([(5.0 * k, y) for y in ys], QPen(QColor(255, 255, 255, 95 if k % 2 == 0 else 60), 1.6 * u))
    xs = np.linspace(5.0 * lo, 5.0 * hi, 60)
    for y in (0.0, FIELD_WIDTH):
        line([(x, y) for x in xs], QPen(QColor(255, 255, 255, 120), 2.0 * u))
    p.restore()


def annotate(frame: np.ndarray, result: FrameResult, thickness: int = 2, offense_team: int | None = None,
             grid: tuple | None = None, best: str | None = None, caption: bool = True, ui: float = 1.0) -> np.ndarray:
    """The film with the read drawn on it (see `paint_film`). `grid` = (H, rect) also draws
    the field model faintly; `best` is the label of the best throw, which wears the
    best-throw colour; `caption` adds the frame number and head count in a corner."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QColor

    from .topdown import font

    out = frame.copy()
    u = max(0.5, frame.shape[0] / 1080.0) * ui
    p, _q = _painter_on(out)
    if grid is not None:
        _film_grid(p, grid[0], grid[1], u)
    paint_film(p, result, u, offense_team=offense_team, best=best, thickness=thickness)
    if caption:
        p.setFont(font(12 * u))
        p.setPen(QColor(255, 255, 255, 150))
        p.drawText(QPointF(10 * u, 22 * u), f"frame {result.frame}  ·  {len(result.players)} players")
    p.end()
    return out


def paint_film(p, result: FrameResult, u: float, offense_team: int | None = None, best: str | None = None,
               thickness: int = 2, scale: float = 1.0) -> None:
    """The read over the film, with any QPainter: a ring under each player's feet in his
    side's colour, a name chip over the players that matter, one outline round a pile, the
    line of scrimmage and the line to gain. Positions are the film's pixels times `scale`;
    `u` sizes lines and text in the painter's own units. Shared by the saved pictures and the
    live overlay window, so both look the same."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPen, QPolygonF

    from . import style
    from .topdown import SLOT_LABEL, font, qcolor, side_name

    p.save()
    p.scale(scale, scale)
    u = u / scale
    colors = getattr(result, "colors", None)
    for name, pts in result.lines:
        if len(pts) >= 2:
            rgb = style.LOS if name == "scrimmage" else style.TO_GAIN
            line = QPolygonF([QPointF(float(a), float(b)) for a, b in pts])
            for pen in (QPen(QColor(*style.PAGE, 110), 7.0 * u), QPen(qcolor(rgb, 235), 3.0 * u)):   # a dark edge, so it reads on white paint
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawPolyline(line)
    taken: list[QRectF] = []
    for rect, pile in pile_outlines(result.players):    # one outline round a pile, and nobody in it named
        x1, y1, x2, y2 = rect
        r = QRectF(x1, y1, x2 - x1, y2 - y1)
        p.setPen(QPen(QColor(*style.CHALK, 230), max(1.0, thickness * 0.75 * u)))
        p.setBrush(QColor(*style.CHALK, 26))
        p.drawRoundedRect(r, 6 * u, 6 * u)
        p.setFont(font(12 * u, QFont.Weight.Bold))
        label = QRectF(x1, y1 - 18 * u, 120 * u, 16 * u)
        p.setPen(QColor(*style.TEXT))
        p.drawText(label, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"PILE · {len(pile)}")
        taken.append(label)
        for m in pile:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(style.side_rgb(side_name(m, offense_team), colors)))
            p.drawEllipse(QPointF(*m.foot_px), 3.5 * u, 3.5 * u)
    people = [m for m in list(result.players) + list(getattr(result, "loose", [])) if m.role != "OFF" and not m.pile]
    for m in people:                                     # rings under the feet first, so no ring covers a name
        rgb = style.side_rgb(side_name(m, offense_team), colors) if (m.role or offense_team is not None) else style.UNKNOWN
        x1, y1, x2, y2 = m.box
        rw = max(14 * u, (x2 - x1) * 0.62)
        rh = rw * 0.36
        c = QPointF(*m.foot_px)
        if best is not None and m.label == best:
            p.setPen(QPen(qcolor(style.BEST, 255), 3.0 * u))
            p.setBrush(qcolor(style.BEST, 60))
            p.drawEllipse(c, rw * 1.35, rh * 1.35)
        p.setPen(QPen(qcolor(rgb, 235 if m.track_id >= 0 else 120), 2.4 * u))
        p.setBrush(qcolor(rgb, 55))
        p.drawEllipse(c, rw, rh)
        taken.append(QRectF(x1, y1, x2 - x1, y2 - y1))
    p.setFont(font(13 * u, QFont.Weight.Bold))
    fm = p.fontMetrics()
    order = sorted(people, key=lambda m: (m.label != best, m.role != "QB", m.role not in ("REC", "DEF")))
    for m in order:
        text = player_label(m) if (m.role or m.label) else ""
        if not text or m.role in ("OL", "DL") and not m.label or (m.role == "DEF" and SLOT_LABEL.match(text)):
            continue
        if m.role in ("OL", "DL") and SLOT_LABEL.match(text):
            continue
        rgb = style.BEST if best is not None and m.label == best else style.side_rgb(side_name(m, offense_team), colors)
        x1, y1, x2, y2 = m.box
        w, h = fm.horizontalAdvance(text) + 12 * u, 19 * u
        cx = (x1 + x2) / 2
        spots = [QRectF(cx - w / 2, y1 - h - 4 * u - dy, w, h) for dy in (0.0, h + 2 * u, 2 * (h + 2 * u))]
        spots += [QRectF(x2 + 4 * u, y1, w, h), QRectF(x1 - 4 * u - w, y1, w, h)]
        own = QRectF(x1, y1, x2 - x1, y2 - y1)
        spot = next((r for r in spots if not any(r.intersects(t) for t in taken if t != own)), spots[0])
        taken.append(spot)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(rgb, 235))
        p.drawRoundedRect(spot, h / 2, h / 2)
        p.setPen(qcolor(style.PAGE))
        p.drawText(spot, Qt.AlignmentFlag.AlignCenter, text)
    p.restore()


def minimap(result: FrameResult, scale: float = 6.0, base: np.ndarray | None = None) -> np.ndarray | None:
    """Top-down field with a dot per calibrated player, or None if nothing is calibrated."""
    pts = [(p.field_yd, p.team, p.track_id) for p in result.players if p.field_yd is not None]
    if not pts:
        return None
    img = (base if base is not None else draw_field(scale)).copy()
    names = {p.track_id: player_label(p) for p in result.players if p.label or p.role}
    for yd, team, tid in pts:
        x, y = field_to_image(yd, scale)[0]
        cv2.circle(img, (int(x), int(y)), max(3, int(scale * 0.6)), team_color(team), -1)
        cv2.putText(img, names.get(tid, str(tid)), (int(x) + 4, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3 * scale / 6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img
