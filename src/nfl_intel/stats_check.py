"""Film against the league's published tracking stats: the numbers the league publishes per
player per game, measured on our tracking and set beside the published ones.

    cushion        a targeted receiver's nearest defender at the snap, in yards
    separation     the same when the ball arrives (the catch or the incompletion)
    time to throw  the snap to the release, seconds. The film can't see the ball, so the
                   release is worked back from where the target was when it arrived
                   (decision.py), leaning on typical hold times: an estimate, not a measurement
    time to LOS    the snap to the ball carrier crossing the line of scrimmage

Two checks, both run by `nfl stats-check`:

    definitions    the same arithmetic on Big Data Bowl 2023 tracking (the league's own chip
                   positions) against the published 2023 weekly numbers. If our cushion is not their
                   cushion on their data, a gap on film says nothing about the film.
    film           each player's average over his plays on film against the published one for the whole
                   game. An average of a few plays strays from the whole game's even with
                   perfect tracking; how far, for each number of plays, is measured on the
                   same BDB set (`bands`), and each gap is read against that.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from .decision import tracks, where
from .gametable import _is_formation_label
from .schema import read_csv

# metric -> (published file, its column, whose stat it is in the play-by-play)
METRICS = {
    "cushion": ("receiving", "avg_cushion", "receiver"),
    "separation": ("receiving", "avg_separation", "receiver"),
    "time_to_throw": ("passing", "avg_time_to_throw", "passer"),
    "time_to_los": ("rushing", "avg_time_to_los", "rusher"),
}
UNITS = {"cushion": "yd", "separation": "yd", "time_to_throw": "s", "time_to_los": "s"}
DEFENSE = ("DEF",)       # coverage players: the BDB set (and so the definition check) has no linemen
SEEN = 0.4                 # s: a player is somewhere at a moment if he was seen this close to it
BACKFIELD = 3.0            # yd behind the line at the snap that makes a back
INPUT_PAST_THROW = 0.2     # s: BDB input frames run this much past the published time to throw (median over 14,059 passes)
COVERED = 0.7              # the BDB set must hold this share of a player's targets that week to judge a weekly average
BAND = 0.8                 # the share of k-play averages that land within a band of the whole game's


# ---------------------------------------------------------------- film

def nearest(paths: dict, label: str, t: float) -> float | None:
    """Yards from `label` to the nearest defender at t seconds after the snap."""
    me = where(paths[label], t, gap=SEEN)
    if me is None:
        return None
    them = [where(v, t, gap=SEEN) for v in paths.values() if v["role"] in DEFENSE]
    d = [float(np.linalg.norm(p - me)) for p in them if p is not None]
    return min(d) if d else None


def carrier(paths: dict, los: float, rusher: str | None) -> str | None:
    """The ball carrier's label on a run: by the play-by-play's name when the film named him,
    else the one back in the backfield, unless the film named that back someone else."""
    last = (rusher or "").split(".")[-1]
    if last and last in paths:
        return last
    backs = []
    for label, tr in paths.items():
        at = where(tr, 0.0, gap=0.5)
        if tr["role"] == "REC" and at is not None and at[0] <= los - BACKFIELD:
            backs.append(label)
    if len(backs) != 1:
        return None
    return backs[0] if _is_formation_label(backs[0]) else None


def time_to_los(track: dict, los: float) -> float | None:
    """Seconds after the snap he crossed the line, if he was seen crossing it (behind the line
    within half a second before), not first picked up past it."""
    t, x = track["t"], track["xy"][:, 0]
    after = np.flatnonzero((t > 0) & (x >= los))
    if len(after) == 0 or after[0] == 0:
        return None
    k = after[0]
    if x[k - 1] >= los or t[k] - t[k - 1] > 0.5:
        return None
    return float(np.interp(los, [x[k - 1], x[k]], [t[k - 1], t[k]]))


def _pbp(season: int, root: Path, cache: dict) -> dict:
    if season not in cache:
        df = pl.read_parquet(root / f"play_by_play_{season}.parquet",
                             columns=["game_id", "play_id", "week", "passer_player_name", "receiver_player_name", "rusher_player_name"])
        cache[season] = {(r["game_id"], r["play_id"]): r for r in df.iter_rows(named=True)}
    return cache[season]


def film_rows(csv_path: str | Path, plays_path: str | Path | None = None, nflverse: str | Path = "data/nflverse",
              _cache: dict | None = None) -> list[dict]:
    """One row per stat measured on a play of one run: whose it is (the play-by-play's name),
    the game, and the value."""
    csv_path = Path(csv_path)
    plays_path = Path(plays_path) if plays_path else csv_path.with_suffix("").with_suffix(".plays.json")
    plays = {p["shot"]: p for p in json.loads(plays_path.read_text())
             if p.get("matched") and p.get("play_type") in ("pass", "run") and p.get("snap") is not None
             and p.get("yards_to_goal") is not None}
    frames = defaultdict(list)
    for f in read_csv(csv_path):
        if f.shot in plays and f.anchored:
            frames[f.shot].append(f)
    cache = {} if _cache is None else _cache
    rows = []
    for shot, p in plays.items():
        if shot not in frames:
            continue
        season = int(p["game_id"][:4])
        pbp = _pbp(season, Path(nflverse), cache).get((p["game_id"], p["play_id"]))
        if pbp is None:
            continue
        paths = tracks(frames[shot], p["snap"])
        los = 110.0 - float(p["yards_to_goal"])
        base = {"game_id": p["game_id"], "season": season, "week": pbp["week"], "team": p["offense"], "play_id": p["play_id"],
                "clip": csv_path.stem}

        def add(metric: str, who: str | None, value: float | None, how: str, base: dict = base) -> None:
            if who and value is not None:
                rows.append({**base, "player": who, "metric": metric, "value": round(value, 3), "how": how})

        throw = p.get("throw")
        if p["play_type"] == "pass" and throw and throw.get("target") in paths:
            target = throw["target"]
            add("cushion", pbp["receiver_player_name"], nearest(paths, target, 0.0), throw.get("how", ""))
            add("separation", pbp["receiver_player_name"], nearest(paths, target, throw["arrived_at"]), throw.get("how", ""))
            add("time_to_throw", pbp["passer_player_name"], throw["thrown_at"], "estimated")
        elif p["play_type"] == "run":
            who = carrier(paths, los, pbp["rusher_player_name"])
            if who is not None:
                add("time_to_los", pbp["rusher_player_name"], time_to_los(paths[who], los), "lone back" if _is_formation_label(who) else "by name")
    return rows


# ---------------------------------------------------------------- Big Data Bowl

KEY = ["game_id", "play_id"]


def _to_nearest(frame: pl.DataFrame, name: str) -> pl.DataFrame:
    """Per play in one frame of BDB tracking: yards from the targeted receiver to the nearest defender."""
    tg = frame.filter(pl.col("player_role") == "Targeted Receiver").select(*KEY, tx="x", ty="y")
    df = frame.filter(pl.col("player_side") == "Defense").select(*KEY, dx="x", dy="y")
    d = ((pl.col("tx") - pl.col("dx")) ** 2 + (pl.col("ty") - pl.col("dy")) ** 2).sqrt()
    return tg.join(df, on=KEY).group_by(KEY).agg(d.min().alias(name))


def bdb_plays(root: str | Path = "data/bdb/2026-prediction", weeks=range(1, 19)) -> pl.DataFrame:
    """A row per 2023 pass in the BDB set: receiver, passer, cushion, separation, time to throw,
    all from the league's own tracking."""
    out = []
    for w in weeks:
        i = pl.read_csv(Path(root) / "train" / f"input_2023_w{w:02d}.csv",
                        columns=["game_id", "play_id", "nfl_id", "frame_id", "player_name", "player_side", "player_role", "x", "y"])
        o = pl.read_csv(Path(root) / "train" / f"output_2023_w{w:02d}.csv")
        key = KEY
        who = i.unique(["game_id", "play_id", "nfl_id"]).select(*key, "nfl_id", "player_side", "player_role", "player_name")
        names = (who.filter(pl.col("player_role").is_in(["Targeted Receiver", "Passer"]))
                 .group_by(key).agg(receiver=pl.col("player_name").filter(pl.col("player_role") == "Targeted Receiver").first(),
                                    passer=pl.col("player_name").filter(pl.col("player_role") == "Passer").first()))
        last = o.filter(pl.col("frame_id") == pl.col("frame_id").max().over(key)).join(who, on=[*key, "nfl_id"])
        ttt = i.group_by(key).agg((pl.col("frame_id").max() / 10.0 - INPUT_PAST_THROW).alias("time_to_throw"))
        out.append(names.join(_to_nearest(i.filter(pl.col("frame_id") == 1), "cushion"), on=key, how="left")
                   .join(_to_nearest(last, "separation"), on=key, how="left")
                   .join(ttt, on=key).with_columns(week=pl.lit(w)))
    return pl.concat(out)


def throw_estimate(root: str | Path = "data/bdb/2026-prediction", weeks=(1, 2, 3), noise: float = 0.4,
                   nflverse: str | Path = "data/nflverse", seed: int = 0) -> dict:
    """The film's way of timing the throw (decision.py: where the target was when the ball
    arrived, less the flight) run on BDB tracking with `noise` yards added, against when the
    ball really left. Says how much of one quarterback's longer hold the estimate keeps."""
    from .bdb import load_week
    from .decision import BALL_SPEED, RELEASE, find_target

    rng = np.random.default_rng(seed)
    pbp = pl.read_parquet(Path(nflverse) / "play_by_play_2023.parquet", columns=["old_game_id", "play_id", "air_yards", "pass_location"])
    pbp = {(int(r["old_game_id"]), int(r["play_id"])): r for r in pbp.iter_rows(named=True)}
    rows = []
    for w in weeks:
        i = load_week(w, root)
        o = pl.read_csv(Path(root) / "train" / f"output_2023_w{w:02d}.csv")
        flip = i.unique(["game_id", "play_id"]).select("game_id", "play_id", "play_direction")
        o = o.join(flip, on=["game_id", "play_id"]).with_columns(
            xn=pl.when(pl.col("play_direction") == "left").then(120.0 - pl.col("x")).otherwise(pl.col("x")),
            yn=pl.when(pl.col("play_direction") == "left").then(53.3 - pl.col("y")).otherwise(pl.col("y")))
        after = {k: g for k, g in o.group_by(["game_id", "play_id"])}
        for (gid, pid), g in i.group_by(["game_id", "play_id"]):
            r = pbp.get((int(gid), int(pid)))
            target = g.filter(pl.col("player_role") == "Targeted Receiver").sort("frame_id")
            qb = g.filter(pl.col("player_role") == "Passer").sort("frame_id")
            if r is None or r["air_yards"] is None or target.is_empty() or qb.is_empty() or (gid, pid) not in after:
                continue
            flight = after[(gid, pid)].filter(pl.col("nfl_id") == target["nfl_id"][0]).sort("frame_id")
            if flight.is_empty():
                continue
            n = int(g["frame_id"].max())
            t = np.r_[target["frame_id"].to_numpy(), n + flight["frame_id"].to_numpy()] / 10.0 - 0.1      # the snap is about frame 1
            xy = np.r_[np.c_[target["xn"], target["yn"]], np.c_[flight["xn"], flight["yn"]]] + rng.normal(0, noise, (len(t), 2))
            qt, qxy = qb["frame_id"].to_numpy() / 10.0 - 0.1, np.c_[qb["xn"], qb["yn"]]
            paths = {"T": {"role": "REC", "t": t, "xy": xy}, "QB": {"role": "QB", "t": qt, "xy": qxy}}
            got = find_target(paths, float(g["los"][0]), float(qxy[0, 1]), float(r["air_yards"]), r["pass_location"] or "", name="T")
            if got is None:
                continue
            spot, thrown = where(paths["T"], got[1]), got[1]
            for _ in range(3):
                passer = where(paths["QB"], min(thrown, qt[-1]), gap=2.0)
                if passer is None or spot is None:
                    break
                thrown = max(0.3, got[1] - RELEASE - float(np.linalg.norm(spot - passer)) / BALL_SPEED)
            rows.append({"game_id": gid, "qb": qb["player_name"][0], "truth": n / 10.0 - INPUT_PAST_THROW, "estimate": thrown})
    d = pl.DataFrame(rows)
    e = d["estimate"] - d["truth"]
    games = d.group_by("game_id", "qb").agg(pl.len().alias("n"), pl.col("truth").mean(), pl.col("estimate").mean()).filter(pl.col("n") >= 8)
    return {"plays": d.height, "bias": float(e.mean()), "within_0.3": float((e.abs() <= 0.3).mean()), "within_0.6": float((e.abs() <= 0.6).mean()),
            "qb_games": games.height, "r": float(np.corrcoef(games["truth"], games["estimate"])[0, 1]),
            "slope": float(np.polyfit(games["truth"], games["estimate"], 1)[0])}


def _published(kind: str, root: str | Path) -> pl.DataFrame:
    return pl.read_parquet(Path(root) / f"{kind}_stats.parquet").filter(pl.col("week") > 0)


def definitions(bdb: pl.DataFrame, nflverse: str | Path = "data/nflverse") -> list[dict]:
    """Our arithmetic on BDB tracking against the league's published 2023 weekly numbers, per player-week
    where the BDB set holds most of his attempts or targets."""
    out = []
    for metric in ("cushion", "separation", "time_to_throw"):
        kind, col, role = METRICS[metric]
        count = "targets" if kind == "receiving" else "attempts"
        pub = _published(kind, nflverse).filter(pl.col("season") == 2023).select(
            pl.col("player_display_name").alias(role), "week", count, pl.col(col).alias("published"))
        ours = bdb.drop_nulls([role, metric]).group_by(role, "week").agg(pl.len().alias("n"), pl.col(metric).mean().alias("ours"))
        j = ours.join(pub, on=[role, "week"]).filter(pl.col("n") >= COVERED * pl.col(count)).drop_nulls(["ours", "published"])
        if j.height < 3:
            continue
        e = j["ours"] - j["published"]
        out.append({"metric": metric, "player_weeks": j.height, "r": float(np.corrcoef(j["ours"], j["published"])[0, 1]),
                    "bias": float(e.mean()), "mae": float(e.abs().mean())})
    return out


def bands(bdb: pl.DataFrame, ks=range(1, 9), draws: int = 200, seed: int = 0) -> dict[str, dict[int, float]]:
    """How far an average of k plays strays from the whole game's on perfect tracking: the 80th
    percentile over every player-game in the BDB set with enough plays, for each k."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[int, float]] = {}
    for metric, (_, _, role) in METRICS.items():
        if metric not in bdb.columns:
            continue
        games = [g[metric].to_numpy() for _, g in bdb.drop_nulls([role, metric]).group_by("game_id", role)]
        out[metric] = {}
        for k in ks:
            off = []
            for v in games:
                if len(v) < max(8, 2 * k):
                    continue
                whole = v.mean()
                for _ in range(max(1, draws // 20)):
                    off.append(abs(rng.choice(v, k, replace=False).mean() - whole))
            if off:
                out[metric][k] = float(np.quantile(off, BAND))
    return out


def band_for(band: dict, metric: str, plays: int) -> float | None:
    """The band for an average of `plays` plays (the widest k measured stands in for more)."""
    by_k = band.get(metric) or {}
    return by_k.get(min(plays, max(by_k))) if by_k else None


# ---------------------------------------------------------------- film against the published numbers

def compare(rows: list[dict], nflverse: str | Path = "data/nflverse", band: dict | None = None) -> pl.DataFrame:
    """Each player-game on film beside the published number for that game."""
    if not rows:
        return pl.DataFrame()
    film = (pl.DataFrame(rows).group_by("season", "week", "game_id", "team", "player", "metric")
            .agg(pl.len().alias("plays"), pl.col("value").mean().alias("film")))
    out = []
    for metric, (kind, col, _) in METRICS.items():
        f = film.filter(pl.col("metric") == metric)
        if f.is_empty():
            continue
        count = {"receiving": "targets", "passing": "attempts", "rushing": "rush_attempts"}[kind]
        pub = _published(kind, nflverse).select("season", "week", pl.col("team_abbr").alias("team"),
                                               pl.col("player_short_name").alias("player"), pl.col(count).alias("published_plays"),
                                               pl.col(col).alias("published"))
        out.append(f.join(pub, on=["season", "week", "team", "player"], how="left"))
    table = pl.concat(out).with_columns(gap=pl.col("film") - pl.col("published"))
    if band:
        table = table.with_columns(band=pl.struct("metric", "plays").map_elements(
            lambda s: band_for(band, s["metric"], s["plays"]), return_dtype=pl.Float64))
        table = table.with_columns(within=pl.col("gap").abs() <= pl.col("band"))
    return table.sort("metric", "week", "team", "player")


def report(csvs, nflverse: str | Path = "data/nflverse", bdb_root: str | Path | None = "data/bdb/2026-prediction",
           out: str | Path | None = None) -> pl.DataFrame:
    cache: dict = {}
    rows = [r for c in csvs for r in film_rows(c, nflverse=nflverse, _cache=cache)]
    band = None
    if bdb_root is not None and Path(bdb_root).exists():
        bdb = bdb_plays(bdb_root)
        print(f"Our arithmetic on the league's own tracking (Big Data Bowl 2023, {bdb.height:,} passes) against the league's published 2023 weekly numbers:")
        for d in definitions(bdb, nflverse):
            u = UNITS[d["metric"]]
            print(f"  {d['metric']:14s} {d['player_weeks']:5d} player-weeks   r {d['r']:.2f}   ours - published {d['bias']:+.2f} {u}   typical gap {d['mae']:.2f} {u}")
        band = bands(bdb)
        est = throw_estimate(bdb_root, nflverse=nflverse)
        print(f"  the film's throw timing on {est['plays']:,} of those passes (0.4 yd of noise added): within 0.3 s on {est['within_0.3']:.0%}, "
              f"0.6 s on {est['within_0.6']:.0%}, {est['bias']:+.2f} s on average;\n"
              f"    over {est['qb_games']} quarterback-games r {est['r']:.2f}, but it keeps {est['slope']:.0%} of how much longer one quarterback holds the ball than another")
    table = compare(rows, nflverse, band)
    if table.is_empty():
        print("nothing on film to compare")
        return table
    print(f"\nFilm against the published numbers, per player per game ({len(rows)} measurements on {len({(r['game_id'], r['play_id']) for r in rows})} plays):")
    with pl.Config(tbl_rows=100, tbl_cols=12, tbl_width_chars=160, float_precision=2, tbl_hide_dataframe_shape=True,
                   tbl_hide_column_data_types=True):
        print(table.drop("season", "game_id").filter(pl.col("published").is_not_null()))
    for metric in METRICS:
        m = table.filter((pl.col("metric") == metric) & pl.col("published").is_not_null())
        if m.is_empty():
            continue
        line = f"  {metric:14s} {m.height:2d} player-games, {int(m['plays'].sum()):3d} plays   film - published {m['gap'].mean():+.2f} {UNITS[metric]} on average"
        if "within" in m.columns and m["band"].is_not_null().any():
            judged = m.filter(pl.col("band").is_not_null())
            line += f"   {int(judged['within'].sum())} of {judged.height} within the band a perfect tracker's {BAND:.0%} would be"
        print(line)
    missing = table.filter(pl.col("published").is_null())
    if not missing.is_empty():
        print(f"  ({missing.height} player-games on film have no published row: the league lists a player only past a minimum of plays)")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        table.write_csv(out)
        print(f"-> {out}")
    return table


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Film against the league's published tracking stats: cushion, separation, time to throw, time to the line.")
    ap.add_argument("csvs", nargs="+", help="tracking CSVs from `nfl run`; each .plays.json sits beside its CSV")
    ap.add_argument("--nflverse", default="data/nflverse")
    ap.add_argument("--bdb", default="data/bdb/2026-prediction", help="Big Data Bowl set for the definition check and the bands")
    ap.add_argument("--out", help="write the per player-game table here (.csv)")
    a = ap.parse_args(argv)
    report(a.csvs, a.nflverse, a.bdb, a.out)


if __name__ == "__main__":
    main()
