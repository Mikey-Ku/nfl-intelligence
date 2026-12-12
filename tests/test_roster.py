"""roster.py: the week's active roster names a jersey number when the on-field list was not on screen."""

import polars as pl

from nfl_intel import roster
from nfl_intel.personnel import OnField


def _rows():
    return [
        {"season": 2026, "week": 3, "team": "CLE", "jersey_number": 4, "full_name": "Deshaun Watson", "position": "QB", "status": "ACT"},
        {"season": 2026, "week": 3, "team": "CLE", "jersey_number": 21, "full_name": "Denzel Ward", "position": "DB", "status": "ACT"},
        {"season": 2026, "week": 3, "team": "CLE", "jersey_number": 37, "full_name": "On The Practice Squad", "position": "DB", "status": "DEV"},
        {"season": 2026, "week": 3, "team": "CLE", "jersey_number": 54, "full_name": "One Fifty Four", "position": "LB", "status": "ACT"},
        {"season": 2026, "week": 3, "team": "CLE", "jersey_number": 54, "full_name": "Another Fifty Four", "position": "DL", "status": "ACT"},
        {"season": 2026, "week": 3, "team": "CAR", "jersey_number": 9, "full_name": "Bryce Young", "position": "QB", "status": "ACT"},
        {"season": 2026, "week": 3, "team": "CAR", "jersey_number": 18, "full_name": "Jalen Coker", "position": "WR", "status": "ACT"},
        {"season": 2026, "week": 3, "team": "CAR", "jersey_number": 21, "full_name": "A Safety", "position": "DB", "status": "ACT"},
        {"season": 2026, "week": 4, "team": "CAR", "jersey_number": 11, "full_name": "Next Week", "position": "WR", "status": "ACT"},
    ]


def test_each_side_is_its_active_players_at_its_positions_with_shared_numbers_left_out():
    cle = [r for r in _rows() if r["team"] == "CLE"]
    assert [p.name for p in roster.side_list(cle, roster.DEFENSE_POSITIONS)] == ["Denzel Ward"]     # 37 not active, 54 shared
    assert [p.number for p in roster.side_list(cle, roster.OFFENSE_POSITIONS)] == [4]


def test_the_week_comes_from_the_game_id():
    assert roster.week_of("2026_03_CAR_CLE") == (2026, 3)
    assert roster.week_of("") is None


def test_weekly_roster_reads_the_game_week_for_both_teams(tmp_path):
    pl.DataFrame(_rows()).write_parquet(tmp_path / "roster_weekly_2026.parquet")
    got = roster.weekly_roster("2026_03_CAR_CLE", "CAR", "CLE", tmp_path)
    assert isinstance(got, OnField)
    assert [p.last_name for p in got.offense] == ["Young", "Coker"]          # the safety is not on the offense's list
    assert [p.last_name for p in got.defense] == ["Ward"]
    assert roster.weekly_roster("2026_03_CAR_CLE", "CAR", "CLE", tmp_path / "missing") is None
    assert roster.weekly_roster("2026_09_JAX_BAL", "JAX", "BAL", tmp_path) is None


def test_the_analyzer_names_numbers_from_the_roster_only_without_the_on_screen_list(tmp_path):
    from nfl_intel.analysis import PlayAnalyzer
    from nfl_intel.playinfo import PlayHeader, PlayRecord

    pl.DataFrame(_rows()).write_parquet(tmp_path / "roster_weekly_2026.parquet")
    rec = PlayRecord(header=PlayHeader(offense="CAR"), matched=True, game_id="2026_03_CAR_CLE", defense="CLE")
    an = PlayAnalyzer(read_plays=False, record=rec, nflverse_root=str(tmp_path))
    assert [p.number for p in an._number_list().offense] == [9, 18]
    rec.on_field = OnField(offense_team="CAR", defense_team="CLE")
    assert an._number_list() is rec.on_field                                   # the screen's list wins
    an.record = PlayRecord(header=PlayHeader(offense="CAR"), matched=False)
    assert an._number_list() is None                                           # no matched play, no guessing


def test_a_suffix_the_ocr_misread_is_not_taken_for_the_surname():
    from nfl_intel.personnel import Listed

    assert Listed(97, "DT", "Bobby Brown IIl").last_name == "Brown"
    assert Listed(97, "DT", "Bobby Brown III").last_name == "Brown"
    assert Listed(13, "WR", "Ill Nameless").last_name == "Nameless"
    assert Listed(1, "WR", "Li").last_name == "Li"
