"""scripts/export_demo.py: plays for the browser demo carry positions in yards and the play log, nothing from the film."""

import importlib.util
import json
from pathlib import Path

from nfl_intel.schema import FrameResult, TrackedPlayer

spec = importlib.util.spec_from_file_location("export_demo", Path(__file__).parent.parent / "scripts" / "export_demo.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def _player(tid, team, role, x, y, label=None, pile=False):
    return TrackedPlayer(track_id=tid, team=team, box=(0, 0, 10, 20), conf=0.9, foot_px=(5, 20), field_yd=(x, y),
                         role=role, label=label, slot=tid, pile=pile)


def _frames():
    out = []
    for k in range(60):                      # 3 s at 20 fps, snap at 1.0 s
        t = k / 20
        out.append(FrameResult(frame=k, t=t, size=(1920, 1080), anchored=True, shot=4, players=[
            _player(1, 0, "QB", 40 - t, 26.0),
            _player(2, 0, "REC", 42 + 3 * t, 10.0, label="Smith"),
            _player(3, 1, "DEF", 48.0, 12.0, label="D1"),
            _player(4, 1, None, 44.0, 30.0),          # no role yet: his kit says defense
            _player(5, None, "OFF", 50.0, 50.0),      # an official: left out
        ]))
    return out


LOG = {"shot": 4, "snap": 1.0, "yards_to_goal": 68, "distance": 10, "play": "Q1 10:00  1st & 10", "offense": "CAR",
       "defense": "CLE", "play_type": "pass", "result": "to Smith, 9 yd", "value": [{"t": 0.5, "value": 6.0, "best": "Smith",
       "catch": 0.8, "typical": 5.5}], "throw": {"target": "Smith", "thrown_at": 1.5, "arrived_at": 2.2, "rank": 1, "of": 3,
       "firm": True, "options": []}, "names": ["Smith"], "kits": {"read_s": 1.0}}


def test_a_play_is_positions_and_the_log_only():
    play = ex.export_play(_frames(), LOG, "live-09")
    assert play["id"] == "live-09-4" and play["los"] == 42.0 and play["to_gain"] == 52.0
    assert play["frames"][0]["t"] == -1.0 and abs(play["frames"][-1]["t"] - 1.95) < 0.06
    first = {p[0]: p for p in play["frames"][0]["p"]}
    assert set(first) == {1, 2, 3, 4}                       # the official is not exported
    assert first[4][3] == 1 and first[2][5] == "Smith"      # role-less man put on the defense by his kit
    assert all(len(p) == 7 for f in play["frames"] for p in f["p"])   # id, x, y, side, role, label, pile: no pixels
    assert "kits" not in play["info"] and "names" not in play["info"]
    assert play["colors"]["offense"].startswith("#")


def test_the_sample_is_marked_made_up_and_the_index_lists_it(tmp_path):
    ex.main(["--sample", "--out", str(tmp_path)])
    index = json.loads((tmp_path / "index.json").read_text())["plays"]
    assert [p["id"] for p in index] == ["sample"] and index[0]["synthetic"]
    sample = json.loads((tmp_path / "plays" / "sample.json").read_text())
    assert sample["synthetic"] and len({p[0] for p in sample["frames"][0]["p"]}) == 22
