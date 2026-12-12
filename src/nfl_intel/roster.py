"""A team's roster for the week, from nflverse, for naming players by their jersey numbers
when NFL Pro's on-field list was not on screen.

The weekly roster holds the whole team (about 50 active players), not the eleven on the
field, so it is used for one thing only: turning a number read off a shirt into a name. The
personnel grouping, the package and the formation's names still need the on-screen list.
A larger list makes the number reader's bar higher, not lower: a number is named only when
it beats every other number on the list by the same margin (`jersey.assign`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .personnel import BACKFIELD, BACKS, D_LINE, LINEBACKERS, LINEMEN, Listed, OnField

OFFENSE_POSITIONS = BACKS | LINEMEN | {"QB", "WR", "TE"}
DEFENSE_POSITIONS = D_LINE | LINEBACKERS | BACKFIELD
ACTIVE = "ACT"


@lru_cache(maxsize=4)
def _season(path: str):
    import polars as pl

    return pl.read_parquet(path, columns=["season", "week", "team", "jersey_number", "full_name", "position", "status"])


def side_list(rows, positions: set[str]) -> list[Listed]:
    """The active players at these positions, minus any number two of them share (a number
    that could be either man names neither)."""
    picked = [r for r in rows if r["status"] == ACTIVE and r["position"] in positions and r["jersey_number"] is not None]
    counts: dict[int, int] = {}
    for r in picked:
        counts[r["jersey_number"]] = counts.get(r["jersey_number"], 0) + 1
    return sorted((Listed(int(r["jersey_number"]), r["position"], r["full_name"]) for r in picked if counts[r["jersey_number"]] == 1),
                  key=lambda p: p.number)


def week_of(game_id: str) -> tuple[int, int] | None:
    """(season, week) from an nflverse game id such as 2026_03_CAR_CLE."""
    parts = game_id.split("_")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    return int(parts[0]), int(parts[1])


def weekly_roster(game_id: str, offense: str, defense: str, root: str | Path = "data/nflverse") -> OnField | None:
    """Both sides' active rosters for the game's week, or None without the file (`nfl data`)."""
    when = week_of(game_id)
    if when is None or not offense or not defense:
        return None
    season, week = when
    path = Path(root) / f"roster_weekly_{season}.parquet"
    if not path.exists():
        return None
    import polars as pl

    df = _season(str(path)).filter((pl.col("season") == season) & (pl.col("week") == week))
    off = df.filter(pl.col("team") == offense).to_dicts()
    de = df.filter(pl.col("team") == defense).to_dicts()
    if not off or not de:
        return None
    return OnField(offense_team=offense, defense_team=defense,
                   offense=side_list(off, OFFENSE_POSITIONS), defense=side_list(de, DEFENSE_POSITIONS))
