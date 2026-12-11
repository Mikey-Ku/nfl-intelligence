"""Film against the league's published tracking stats: the stats measured on a run, and set beside the published numbers."""

import json

import numpy as np
import polars as pl

from nfl_intel.stats_check import band_for, bands, carrier, compare, film_rows, nearest, time_to_los
from nfl_intel.schema import FrameResult, TrackedPlayer, write_csv

LOS = 70.0          # 40 yards from the goal line


def _path(role, xy0, v=(0.0, 0.0), t0=-1.0, t1=4.0):
    t = np.arange(t0, t1, 0.05)
    return {"role": role, "t": t, "xy": np.array(xy0) + np.outer(t.clip(0), v)}


def test_nearest_counts_coverage_players_only():
    paths = {"Golden": _path("REC", (70.0, 10.0)), "Terrell": _path("DEF", (78.0, 10.0)), "DL1": _path("DL", (71.0, 11.0))}
    assert nearest(paths, "Golden", 0.0) == 8.0                    # the lineman a yard away is not his cushion


def test_the_carrier_is_the_named_runner_or_the_one_unnamed_back():
    back = _path("REC", (63.0, 26.7), v=(5.0, 0.0))
    assert carrier({"Hubbard": back, "R1": _path("REC", (70.0, 5.0))}, LOS, "C.Hubbard") == "Hubbard"
    assert carrier({"R3": back, "R1": _path("REC", (70.0, 5.0))}, LOS, "C.Hubbard") == "R3"
    assert carrier({"Judkins": back}, LOS, "D.Watson") is None     # the back is someone else: a quarterback run
    assert carrier({"R3": back, "R4": _path("REC", (64.0, 30.0))}, LOS, "C.Hubbard") is None


def test_time_to_the_line_is_when_he_is_seen_crossing_it():
    assert abs(time_to_los(_path("REC", (63.0, 26.7), v=(5.0, 0.0)), LOS) - 1.4) < 0.02
    late = _path("REC", (63.0, 26.7), v=(5.0, 0.0))
    seen = late["t"] > 2.0                                          # lost behind the line, picked up past it
    assert time_to_los({"t": late["t"][seen], "xy": late["xy"][seen]}, LOS) is None


def _run(tmp_path):
    """Two shots at 20 fps, the snap at 1.0 s in each. Shot 2 a pass: Golden runs 10 yd/s from
    the line, Terrell sits 8 yards off him, a lineman stands beside him. Shot 4 a run: the lone
    back, unnamed, crosses the line 1.4 s after the snap."""
    frames = []
    for i in range(80):
        t = i / 20.0
        gone = max(0.0, min(t - 1.0, 2.0)) * 10.0
        frames.append(FrameResult(frame=i, t=t, size=(100, 100), shot=2, anchored=True, players=[
            TrackedPlayer(1, 0, (0, 0, 10, 20), 0.9, (5, 20), (LOS + gone, 10.0), role="REC", label="Golden"),
            TrackedPlayer(2, 0, (20, 0, 30, 20), 0.9, (25, 20), (65.0, 26.7), role="QB", label="QB"),
            TrackedPlayer(3, 1, (40, 0, 50, 20), 0.9, (45, 20), (78.0, 10.0), role="DEF", label="Terrell"),
            TrackedPlayer(4, 1, (60, 0, 70, 20), 0.9, (65, 20), (71.0, 11.0), role="DL", label="D2")]))
    for i in range(80):
        t = i / 20.0
        frames.append(FrameResult(frame=100 + i, t=t, size=(100, 100), shot=4, anchored=True, players=[
            TrackedPlayer(5, 0, (0, 0, 10, 20), 0.9, (5, 20), (63.0 + max(0.0, t - 1.0) * 5.0, 26.7), role="REC", label="R3"),
            TrackedPlayer(6, 0, (20, 0, 30, 20), 0.9, (25, 20), (65.0, 26.7), role="QB", label="QB")]))
    write_csv(tmp_path / "clip.csv", frames)
    common = {"matched": True, "game_id": "2026_03_GB_ATL", "offense": "GB", "defense": "ATL", "yards_to_goal": 40.0, "snap": 1.0}
    plays = [{**common, "shot": 2, "play_id": 7, "play_type": "pass",
              "throw": {"target": "Golden", "thrown_at": 0.6, "arrived_at": 1.0, "how": "by name"}},
             {**common, "shot": 4, "play_id": 9, "play_type": "run"}]
    (tmp_path / "clip.plays.json").write_text(json.dumps(plays))
    nv = tmp_path / "nflverse"
    nv.mkdir()
    pl.DataFrame({"game_id": ["2026_03_GB_ATL"] * 2, "play_id": [7.0, 9.0], "week": [3, 3],
                  "passer_player_name": ["J.Love", None], "receiver_player_name": ["M.Golden", None],
                  "rusher_player_name": [None, "J.Jacobs"]}).write_parquet(nv / "play_by_play_2026.parquet")
    return tmp_path / "clip.csv", nv


def test_film_rows_measure_each_stat_for_the_play_by_plays_player(tmp_path):
    csv, nv = _run(tmp_path)
    got = {r["metric"]: r for r in film_rows(csv, nflverse=nv)}
    assert set(got) == {"cushion", "separation", "time_to_throw", "time_to_los"}
    assert (got["cushion"]["player"], got["cushion"]["value"], got["cushion"]["week"]) == ("M.Golden", 8.0, 3)
    assert abs(got["separation"]["value"] - 2.0) < 0.1              # at 80, two yards past Terrell when the ball came
    assert (got["time_to_throw"]["player"], got["time_to_throw"]["value"]) == ("J.Love", 0.6)
    assert got["time_to_los"]["player"] == "J.Jacobs" and abs(got["time_to_los"]["value"] - 1.4) < 0.06
    assert got["time_to_los"]["how"] == "lone back"


def test_compare_puts_the_published_number_beside_the_film_and_reads_the_gap_against_the_band(tmp_path):
    csv, nv = _run(tmp_path)
    pl.DataFrame({"season": [2026], "week": [3], "team_abbr": ["GB"], "player_short_name": ["M.Golden"], "targets": [7],
                  "avg_cushion": [6.5], "avg_separation": [2.2]}).write_parquet(nv / "receiving_stats.parquet")
    pl.DataFrame({"season": [2026], "week": [3], "team_abbr": ["GB"], "player_short_name": ["J.Love"], "attempts": [30],
                  "avg_time_to_throw": [2.8]}).write_parquet(nv / "passing_stats.parquet")
    pl.DataFrame({"season": [2026], "week": [3], "team_abbr": ["GB"], "player_short_name": ["X.Other"], "rush_attempts": [12],
                  "avg_time_to_los": [2.7]}).write_parquet(nv / "rushing_stats.parquet")
    t = compare(film_rows(csv, nflverse=nv), nv, band={"cushion": {1: 1.0}, "separation": {1: 1.0}, "time_to_throw": {1: 0.5}})
    row = {r["metric"]: r for r in t.iter_rows(named=True)}
    assert (row["cushion"]["published"], row["cushion"]["gap"], row["cushion"]["within"]) == (6.5, 1.5, False)
    assert row["separation"]["within"] and abs(row["time_to_throw"]["gap"] + 2.2) < 1e-9
    assert row["time_to_los"]["published"] is None                  # no published row for him: listed, not judged


def test_bands_narrow_as_plays_are_added():
    rng = np.random.default_rng(1)
    bdb = pl.DataFrame({"game_id": np.repeat(np.arange(30), 12), "receiver": np.repeat([f"P{i}" for i in range(30)], 12),
                        "passer": "Q", "separation": rng.gamma(2.0, 1.5, 360)})
    b = bands(bdb, ks=(1, 2, 4))["separation"]
    assert b[1] > b[2] > b[4] > 0
    assert band_for({"separation": b}, "separation", 9) == b[4]     # more plays than measured: the widest k stands in
    assert band_for({}, "separation", 2) is None
