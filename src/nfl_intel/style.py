"""One palette and one typeface for everything the project draws: the top-down view, the
panel and the boxes on the film.

Colours go by side of the ball: each side wears its team's colour once the play is read
(`play_colors`), and blue for the offense, orange for the defense until then.
"""

from __future__ import annotations

# RGB
PAGE = (14, 16, 20)            # behind everything
TURF = (27, 43, 34)            # the field: a dark, quiet green so the players carry the picture
END_ZONE = (22, 35, 28)
CHALK = (255, 255, 255)        # painted lines, drawn faint
OFFENSE = (84, 166, 255)
DEFENSE = (255, 128, 82)
UNKNOWN = (168, 174, 186)
BEST = (61, 220, 151)          # the best throw
LOS = (236, 238, 242)          # line of scrimmage
TO_GAIN = (255, 210, 63)       # line to gain, yellow as on television
TEXT = (240, 241, 244)
MUTED = (150, 156, 168)
GOOD = (61, 220, 151)
BAD = (255, 99, 99)

FONTS = [".AppleSystemUIFont", "Helvetica Neue", "Helvetica", "Arial"]


def side_rgb(side: str | None, colors: dict | None = None) -> tuple[int, int, int]:
    """The colour a side of the ball is drawn in: the play's team colours when known
    (`play_colors`), else blue for the offense and orange for the defense."""
    if colors and side in colors:
        return colors[side]
    return OFFENSE if side == "offense" else DEFENSE if side == "defense" else UNKNOWN


def bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return rgb[2], rgb[1], rgb[0]


# Each team's colours as drawn on the dark field (nflverse abbreviations): the one it is best
# known by, then its second. Picked by hand from the team's own colours, lifted where the real
# one is too dark to read on the turf (navy, brown, midnight green, forest green).
TEAMS = {
    "ARI": ("#D7264F", "#FFB612"), "ATL": ("#E03A3E", "#A5ACAF"), "BAL": ("#7A5CDB", "#C9A227"), "BUF": ("#2F6FE0", "#E0334B"),
    "CAR": ("#1E9ED9", "#BFC0BF"), "CHI": ("#E8622A", "#3B5BA5"), "CIN": ("#FB5F24", "#BBBBBB"), "CLE": ("#FF5A1F", "#9C6B3C"),
    "DAL": ("#2F6FD6", "#A3AEB5"), "DEN": ("#FB5F24", "#3A6FB5"), "DET": ("#1E90D6", "#B0B7BC"), "GB": ("#3E9A5C", "#FFB612"),
    "HOU": ("#3D6EA8", "#D6334A"), "IND": ("#2F6FC9", "#A2AAAD"), "JAX": ("#1A9AA8", "#D7A22A"), "KC": ("#E8304A", "#FFB81C"),
    "LV": ("#B7BDC0", "#8A8D8F"), "LAC": ("#2A9AE0", "#FFC20E"), "LA": ("#2F6FD6", "#FFB21A"), "MIA": ("#13A7B0", "#FC6A2A"),
    "MIN": ("#8159C9", "#FFC62F"), "NE": ("#3A63B8", "#D6334A"), "NO": ("#D3BC8D", "#9AA0A6"), "NYG": ("#3A5FC9", "#D6334A"),
    "NYJ": ("#2E9466", "#E8EAEC"), "PHI": ("#2C8C8A", "#A5ACAF"), "PIT": ("#FFB612", "#A5ACAF"), "SF": ("#D6333B", "#C9AA6E"),
    "SEA": ("#3D6EB8", "#69BE28"), "TB": ("#E33B3B", "#FF8A2A"), "TEN": ("#4B92DB", "#3A5FA0"), "WAS": ("#A8323A", "#FFB612"),
}


def _hex(code: str) -> tuple[int, int, int]:
    return int(code[1:3], 16), int(code[3:5], 16), int(code[5:7], 16)


def _apart(a, b, by: float = 95.0) -> bool:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 >= by


def play_colors(offense: str | None, defense: str | None) -> dict[str, tuple[int, int, int]]:
    """The colour each side of the ball is drawn in on this play: each team's own. A team whose
    colour is too near the other team's, or the best-throw green, wears its second colour;
    failing that, the side's default."""
    out = {"offense": OFFENSE, "defense": DEFENSE}

    def fits(c, others):                           # clear of the other team, and not the best-throw green itself
        return all(_apart(c, t) for t in others) and _apart(c, BEST, 60.0)

    for side, team in (("offense", offense), ("defense", defense)):
        others = [out["offense"]] if side == "defense" else []
        options = [_hex(c) for c in TEAMS.get(team or "", ())]
        pick = next((c for c in options if fits(c, others)), None)
        if pick is None:
            pick = next((c for c in (OFFENSE, DEFENSE) if fits(c, others)), out[side])
        out[side] = pick
    return out
