"""One palette and one typeface for everything the project draws: the top-down view, the
panel and the boxes on the film.

Colours go by side of the ball, not by jersey: the offense is always blue and the defense
always orange, on every play and every game, so a picture reads the same way each time.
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


def side_rgb(side: str | None) -> tuple[int, int, int]:
    return OFFENSE if side == "offense" else DEFENSE if side == "defense" else UNKNOWN


def bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return rgb[2], rgb[1], rgb[0]
