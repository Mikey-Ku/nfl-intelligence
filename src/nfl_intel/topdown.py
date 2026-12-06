"""Top-down view of an anchored play: a slice of the real field, players by side, the best throw.

Same picture as the Big Data Bowl demo, drawn from film. The offense always moves left to
right, and its left is at the top. Drawn with QPainter, in the panel's typeface, so the two
read as one picture.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen

from . import style
from .draw import PILE_SPAN
from .field import FIELD_WIDTH, HASH_INSET
from .fieldtrack import chains

OFFENSE_ROLES = ("QB", "REC", "OL")
DEFENSE_ROLES = ("DEF", "DL")
SLOT_LABEL = re.compile(r"^[RD][\d?]+$")       # "R2", "D5": a place in the formation, not a name


def _app() -> None:
    """Text needs a running Qt application; make one if the caller has none."""
    if QGuiApplication.instance() is None:
        _app.keep = QGuiApplication([])          # type: ignore[attr-defined]


def qcolor(rgb, alpha: int = 255) -> QColor:
    return QColor(rgb[0], rgb[1], rgb[2], alpha)


def font(px: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont()
    f.setFamilies(style.FONTS)
    f.setPixelSize(max(1, int(round(px))))
    f.setWeight(weight)
    return f


def to_bgr(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    h, w = img.height(), img.width()
    arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, img.bytesPerLine())[:, : w * 3].reshape(h, w, 3)
    return np.ascontiguousarray(arr[..., ::-1])


class FieldSlice:
    """The part of the field a play happens on, drawn once."""

    def __init__(self, los: float, height: int = 720, behind: float = 15.0, ahead: float = 35.0, to_go: float | None = None,
                 ui: float = 1.0):
        _app()
        self.los = los
        self.x0 = max(0.0, los - behind)
        self.x1 = min(120.0, max(los + ahead, self.x0 + 40.0))
        self.x0 = min(self.x0, self.x1 - 40.0)
        self.scale = height / FIELD_WIDTH
        self.height = height
        self.width = int((self.x1 - self.x0) * self.scale)
        self.k = height / 720.0 * ui            # everything is sized for a 720-line picture; `ui` scales dots and text for a small one
        self.to_go = to_go
        self.image = QImage(self.width, height, QImage.Format.Format_RGB32)
        self.image.fill(qcolor(style.TURF))
        p = QPainter(self.image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self._paint(p)
        p.end()
        self.base = to_bgr(self.image)

    def _paint(self, p: QPainter) -> None:
        k, h = self.k, self.height
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(style.END_ZONE))
        if self.x0 < 10:
            p.drawRect(QRectF(0, 0, self.pxf(10.0), h))
        if self.x1 > 110:
            p.drawRect(QRectF(self.pxf(110.0), 0, self.width - self.pxf(110.0), h))
        for yard in range(int(np.ceil(self.x0)), int(self.x1) + 1):
            x = self.pxf(yard)
            if yard % 5 == 0 and 10 <= yard <= 110:
                goal = yard in (10, 110)
                p.setPen(QPen(qcolor(style.CHALK, 120 if goal else 46 if yard % 10 == 0 else 26), (2.0 if goal else 1.2) * k))
                p.drawLine(QPointF(x, 0), QPointF(x, h))
                if yard % 10 == 0 and 20 <= yard <= 100:
                    n = yard - 10 if yard <= 60 else 110 - yard
                    p.setFont(font(26 * k, QFont.Weight.DemiBold))
                    p.setPen(qcolor(style.CHALK, 52))
                    for cy in (h * 0.115, h * 0.885):
                        p.drawText(QRectF(x - 40 * k, cy - 18 * k, 80 * k, 36 * k), Qt.AlignmentFlag.AlignCenter, str(n))
            elif 10 < yard < 110:
                p.setPen(QPen(qcolor(style.CHALK, 44), 1.0 * k))
                for hy in (HASH_INSET, FIELD_WIDTH - HASH_INSET):
                    p.drawLine(QPointF(x, hy * self.scale - 4 * k), QPointF(x, hy * self.scale + 4 * k))
                for edge in (1.5 * k, h - 1.5 * k):         # the sideline ticks, as painted
                    p.drawLine(QPointF(x, edge - 3 * k), QPointF(x, edge + 3 * k))
        lines = [(self.los, style.LOS, "LOS")]
        if self.to_go is not None and self.los + self.to_go < 110:
            lines.append((self.los + self.to_go, style.TO_GAIN, "1ST"))
        for x, rgb, tag in lines:
            px = self.pxf(x)
            p.setPen(QPen(qcolor(rgb), 2.0 * k))
            p.drawLine(QPointF(px, 0), QPointF(px, h))
            p.setFont(font(10 * k, QFont.Weight.Bold))
            w = p.fontMetrics().horizontalAdvance(tag) + 10 * k
            chip = QRectF(px - w / 2, 8 * k, w, 16 * k)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(rgb))
            p.drawRoundedRect(chip, 8 * k, 8 * k)
            p.setPen(qcolor(style.PAGE))
            p.drawText(chip, Qt.AlignmentFlag.AlignCenter, tag)

    def pxf(self, x: float) -> float:
        return (x - self.x0) * self.scale

    def px(self, x: float) -> int:
        return int(round(self.pxf(x)))

    def Pf(self, pt) -> QPointF:
        return QPointF(self.pxf(pt[0]), (FIELD_WIDTH - pt[1]) * self.scale)

    def P(self, pt) -> tuple[int, int]:
        # y is flipped so the offense's left is at the top of the picture
        return self.px(pt[0]), int(round((FIELD_WIDTH - pt[1]) * self.scale))


def side_of(p, offense_team: int | None, los: float) -> int | None:
    """The jersey group a player is drawn as: his role decides, then where he stands, then his shirt."""
    if offense_team is None:
        return p.team
    if p.role in OFFENSE_ROLES:
        return offense_team
    if p.role in DEFENSE_ROLES:
        return 1 - offense_team
    return p.team


def side_name(p, offense_team: int | None) -> str | None:
    """'offense' or 'defense' for a player, or None when it isn't known."""
    if p.role in OFFENSE_ROLES:
        return "offense"
    if p.role in DEFENSE_ROLES:
        return "defense"
    if offense_team is None or p.team is None:
        return None
    return "offense" if p.team == offense_team else "defense"


def _free(rect: QRectF, taken: list[QRectF]) -> bool:
    return not any(rect.intersects(t) for t in taken)


def draw_topdown(view: FieldSlice, analysis, trails: dict[int, list] | None = None, trail: int = 30) -> np.ndarray:
    img = view.image.copy()
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    _draw_play(p, view, analysis, trails, trail)
    p.end()
    return to_bgr(img)


def _draw_play(p: QPainter, view: FieldSlice, analysis, trails, trail: int) -> None:
    anchor = analysis.anchor
    k = view.k
    unseen = {id(x) for x in analysis.unseen}
    players = [x for x in list(analysis.players) + list(getattr(analysis, "loose", [])) + list(analysis.unseen)
               if x.field_yd is not None and -2 < x.field_yd[1] < FIELD_WIDTH + 2 and view.x0 - 1 < x.field_yd[0] < view.x1 + 1
               and x.role != "OFF"]
    ids = {id(x): sid for x, sid in zip(analysis.players, analysis.slot_ids)}
    numbers = getattr(analysis, "numbers", {}) or {}
    offense_team = anchor.offense_team if anchor is not None else None
    sides = {id(x): side_name(x, offense_team) for x in players}
    colors = getattr(analysis, "colors", None)

    # piles: one soft area each, a head count, and no names
    piled = [x for x in players if x.pile]
    piles: list[tuple[QPointF, float, int]] = []
    if piled:
        where = np.array([x.field_yd for x in piled])
        group = chains(where, PILE_SPAN)
        for g in np.unique(group):
            pts = where[group == g]
            if len(pts) < 2:
                continue
            centre = pts.mean(axis=0)
            radius = (float(np.linalg.norm(pts - centre, axis=1).max()) + 1.2) * view.scale
            c = view.Pf(centre)
            p.setPen(QPen(qcolor(style.CHALK, 70), 1.2 * k, Qt.PenStyle.DashLine))
            p.setBrush(qcolor(style.CHALK, 20))
            p.drawEllipse(c, radius, radius)
            piles.append((c, radius, len(pts)))

    # trails: each player's last moments, fading out behind him
    if trails is not None:
        seen = set()
        for x in players:
            if x.pile:
                continue
            sid = ids.get(id(x), x.track_id)
            seen.add(sid)
            hist = trails.setdefault(sid, [])
            hist.append(x.field_yd)
            del hist[:-trail]
            rgb = style.side_rgb(sides[id(x)], colors)
            n = len(hist)
            for i, (a, b) in enumerate(zip(hist, hist[1:])):
                pen = QPen(qcolor(rgb, int(95 * ((i + 1) / n) ** 1.5)), 2.6 * k)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(view.Pf(a), view.Pf(b))
        for sid in [s for s in trails if s not in seen]:
            del trails[sid]

    best = analysis.best
    by_label = {s.label: s for s in analysis.scores}
    qb = next((x for x in players if x.role == "QB" and not x.pile), None)
    target = next((x for x in players if best is not None and x.label == best.label and not x.pile), None)
    if qb is not None and target is not None:
        pen = QPen(qcolor(style.BEST, 200), 2.0 * k)
        pen.setDashPattern([3.0, 2.5])
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(view.Pf(qb.field_yd), view.Pf(target.field_yd))

    # the players: flat discs, the jersey number inside when the film has read it
    taken: list[QRectF] = []
    sized = []
    for x in players:
        c = view.Pf(x.field_yd)
        rgb = style.side_rgb(sides[id(x)], colors)
        if x.pile:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(rgb, 150))
            p.drawEllipse(c, 3.2 * k, 3.2 * k)
            continue
        number = numbers.get(ids.get(id(x)))
        big = x.role not in ("OL", "DL") or number is not None
        r = (10.5 if big else 7.5) * k
        sized.append((x, c, r, number))
        taken.append(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r))
    for x, c, r, number in sized:
        rgb = style.side_rgb(sides[id(x)], colors)
        if x is target:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(style.BEST, 55))
            p.drawEllipse(c, r + 9 * k, r + 9 * k)
            p.setPen(QPen(qcolor(style.BEST), 2.0 * k))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r + 5 * k, r + 5 * k)
        p.setPen(QPen(qcolor(style.TURF), 2.0 * k))           # a hairline of turf keeps touching discs apart
        if id(x) in unseen:                                     # lost by the detector: a ring where he should be by now
            p.setBrush(qcolor(style.TURF))
            p.drawEllipse(c, r, r)
            p.setPen(QPen(qcolor(rgb, 200), 1.8 * k))
            p.drawEllipse(c, r - 1.5 * k, r - 1.5 * k)
        else:
            p.setBrush(qcolor(rgb))
            p.drawEllipse(c, r, r)
        if number is not None:
            p.setFont(font((9.5 if number < 10 else 9.0) * k, QFont.Weight.Bold))
            p.setPen(qcolor(rgb) if id(x) in unseen else qcolor(style.PAGE))
            p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, str(number))

    # labels: who matters most first, each where it covers nobody
    def priority(item):
        x = item[0]
        if x is target:
            return 0
        if x.role == "QB":
            return 1
        if x.label in by_label:
            return 2 - by_label[x.label].expected_yards / 100.0
        return 3
    p.setFont(font(10 * k, QFont.Weight.DemiBold))
    for c, radius, n in piles:
        text = f"PILE · {n}"
        w, hgt = p.fontMetrics().horizontalAdvance(text) + 4, 14 * k
        spots = [QRectF(c.x() - w / 2, c.y() - radius - hgt - 3 * k, w, hgt), QRectF(c.x() - w / 2, c.y() + radius + 3 * k, w, hgt),
                 QRectF(c.x() + radius + 4 * k, c.y() - hgt / 2, w, hgt), QRectF(c.x() - radius - 4 * k - w, c.y() - hgt / 2, w, hgt)]
        spot = next((r for r in spots if _free(r, taken)), None)
        if spot is not None:
            taken.append(spot)
            p.setPen(qcolor(style.TEXT, 150))
            p.drawText(spot, Qt.AlignmentFlag.AlignCenter, text)
    for x, c, r, number in sorted(sized, key=priority):
        name = x.label or ""
        if x.role == "QB" and (not name or SLOT_LABEL.match(name)):
            name = "QB"
        score = by_label.get(x.label)
        if x.role in ("OL", "DL") or (SLOT_LABEL.match(name) and score is None) or not name:
            continue
        stat = f"{score.expected_yards:.1f} yd" if score is not None else ""
        p.setFont(font(11.5 * k, QFont.Weight.DemiBold))
        wn = p.fontMetrics().horizontalAdvance(name)
        p.setFont(font(10.5 * k))
        ws = p.fontMetrics().horizontalAdvance(stat) + 5 * k if stat else 0.0
        w, hgt, gap = wn + ws + (14 * k if x is target else 0), 15 * k, 5 * k
        spots = [(c.x() + r + gap, c.y() - hgt / 2), (c.x() - r - gap - w, c.y() - hgt / 2),
                 (c.x() - w / 2, c.y() - r - gap - hgt), (c.x() - w / 2, c.y() + r + gap),
                 (c.x() + r, c.y() - r - hgt), (c.x() + r, c.y() + r)]
        spot = next((QRectF(sx, sy, w, hgt) for sx, sy in spots if _free(QRectF(sx, sy, w, hgt), taken)), None)
        if spot is None:
            if x is not target and x.role != "QB":
                continue
            spot = QRectF(spots[0][0], spots[0][1], w, hgt)
        taken.append(spot)
        tx = spot.left()
        if x is target:                                         # the best throw wears a pill
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(style.BEST))
            p.drawRoundedRect(spot.adjusted(-2 * k, -2 * k, 2 * k, 2 * k), 9.5 * k, 9.5 * k)
            tx += 7 * k
            ink, sub = qcolor(style.PAGE), qcolor(style.PAGE, 190)
        else:                                                   # a dark backing, so no painted line runs through the name
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(style.TURF, 215))
            p.drawRoundedRect(spot.adjusted(-4 * k, -1 * k, 4 * k, 1 * k), 7.5 * k, 7.5 * k)
            ink, sub = qcolor(style.TEXT), qcolor(style.MUTED)
        p.setFont(font(11.5 * k, QFont.Weight.DemiBold))
        p.setPen(ink)
        p.drawText(QRectF(tx, spot.top(), wn + 2, hgt), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, name)
        if stat:
            p.setFont(font(10.5 * k))
            p.setPen(sub)
            p.drawText(QRectF(tx + wn + 5 * k, spot.top(), ws + 2, hgt), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, stat)


def title_for(analysis) -> str:
    parts = []
    if analysis.record is not None and analysis.record.header.complete:
        parts.append(analysis.record.summary)
    if analysis.since_snap is not None:
        parts.append(f"{analysis.since_snap:+.1f} s from the snap")
    elif analysis.anchor is not None:
        parts.append("before the snap")
    return "   ".join(parts)


def view_for(analysis, height: int = 720, ui: float = 1.0) -> FieldSlice:
    to_go = analysis.record.header.distance if analysis.record is not None else None
    return FieldSlice(analysis.anchor.los_abs, height=height, to_go=to_go, ui=ui)


def rounded(img: np.ndarray, radius: int = 10, page=style.PAGE) -> np.ndarray:
    """The picture with its corners rounded off into the page colour."""
    h, w = img.shape[:2]
    r = min(radius, h // 2, w // 2)
    if r <= 0:
        return img
    yy, xx = np.mgrid[:r, :r]
    corner = np.clip(r - np.hypot(r - 0.5 - xx, r - 0.5 - yy) + 0.5, 0.0, 1.0)[..., None]   # 1 inside, antialiased edge
    out = img.copy()
    bg = np.array(style.bgr(page), np.float32)
    for sy, sx in ((slice(0, r), slice(0, r)), (slice(0, r), slice(w - r, w)), (slice(h - r, h), slice(0, r)), (slice(h - r, h), slice(w - r, w))):
        a = corner[:: 1 if sy.start == 0 else -1, :: 1 if sx.start == 0 else -1]
        out[sy, sx] = (out[sy, sx] * a + bg * (1 - a)).astype(np.uint8)
    return out


def compose(field: np.ndarray, panel: np.ndarray | None, pad: int = 16) -> np.ndarray:
    """The field and the panel side by side on the page colour, with a margin round both."""
    page = style.bgr(style.PAGE)
    field = rounded(field)
    h = field.shape[0] if panel is None else max(field.shape[0], panel.shape[0])
    w = field.shape[1] + (0 if panel is None else pad + panel.shape[1])
    out = np.empty((h + 2 * pad, w + 2 * pad, 3), np.uint8)
    out[:] = page
    out[pad : pad + field.shape[0], pad : pad + field.shape[1]] = field
    if panel is not None:
        x = pad + field.shape[1] + pad
        out[pad : pad + panel.shape[0], x : x + panel.shape[1]] = panel
    return out


class TopDownWriter:
    """Writes one top-down video per anchored shot, with the stats panel beside it."""

    def __init__(self, out_dir: str | Path, stem: str, fps: float, height: int = 720, panel_width: int = 450):
        self.out_dir, self.stem, self.fps = Path(out_dir), stem, fps
        self.height, self.panel_width = height, panel_width
        self.pad = 16
        self.paths: list[Path] = []
        self._writer = None
        self._key = None
        self._view: FieldSlice | None = None
        self._trails: dict[int, list] = {}
        self._last = None

    def add(self, result, analysis, snapshot) -> np.ndarray | None:
        from .panel import qimage_to_bgr, render_panel

        if analysis.anchor is None or not analysis.players:
            return None
        key = (result.shot, round(analysis.anchor.los_abs, 1), analysis.anchor.direction)
        if key != self._key:
            self.close()
            self._key, self._trails = key, {}
            self._view = view_for(analysis, self.height)
            size = (self._view.width + 3 * self.pad + self.panel_width, self.height + 2 * self.pad)
            path = self.out_dir / f"{self.stem}.shot{result.shot}.topdown.mp4"
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
            self.paths.append(path)
        view = self._view
        field = draw_topdown(view, analysis, self._trails)
        panel = np.empty((self.height, self.panel_width, 3), np.uint8)
        panel[:] = style.bgr(style.PAGE)
        if snapshot is not None:
            dpr = 1.4
            drawn = qimage_to_bgr(render_panel(snapshot, int(self.panel_width / dpr), int(self.height / dpr), dpr=dpr))
            ph, pw = min(drawn.shape[0], self.height), min(drawn.shape[1], self.panel_width)
            panel[:ph, :pw] = drawn[:ph, :pw]
        frame = compose(field, panel, self.pad)
        self._writer.write(frame)
        self._last = frame
        return frame

    def close(self, hold: float = 1.5) -> None:
        if self._writer is not None:
            if self._last is not None:
                for _ in range(int(hold * self.fps)):
                    self._writer.write(self._last)
            self._writer.release()
        self._writer, self._key, self._last = None, None, None
