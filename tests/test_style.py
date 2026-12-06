from nfl_intel.style import BEST, DEFENSE, OFFENSE, TEAMS, _apart, _hex, play_colors


def test_each_side_wears_its_teams_colour():
    c = play_colors("CAR", "CLE")
    assert c == {"offense": _hex(TEAMS["CAR"][0]), "defense": _hex(TEAMS["CLE"][0])}


def test_two_teams_in_one_colour_are_told_apart():
    for offense in TEAMS:
        for defense in TEAMS:
            if offense != defense:
                c = play_colors(offense, defense)
                assert _apart(c["offense"], c["defense"]), (offense, defense)
                assert _apart(c["offense"], BEST, 60.0) and _apart(c["defense"], BEST, 60.0), (offense, defense)
    assert play_colors("DEN", "CIN")["defense"] == _hex(TEAMS["CIN"][1])     # two oranges: the defense wears its second colour


def test_before_the_play_is_read_the_sides_are_blue_and_orange():
    assert play_colors(None, None) == {"offense": OFFENSE, "defense": DEFENSE}
