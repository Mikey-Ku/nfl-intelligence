"""scripts/tracking_results.py: run logs and hand-labelled plays become one results file."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("tracking_results", Path(__file__).parent.parent / "scripts" / "tracking_results.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


def test_the_fps_line_of_a_run_is_read():
    line = "/x/data/clips/live-02.mp4: 7384 frames, 134545 rows -> /x/outputs/v14/live-02.csv  (14.5 fps, 814 track ids, 25 picked up late)"
    m = tr.FPS_LINE.search(line)
    assert (m["clip"], int(m["frames"]), int(m["rows"]), float(m["fps"])) == ("live-02", 7384, 134545, 14.5)


def test_clips_mostly_between_plays_are_left_out_of_the_range(tmp_path):
    (tmp_path / "v1.a.log").write_text("  shot 1 ...\n/c/a.mp4: 1000 frames, 20000 rows -> o.csv  (14.0 fps, 9 track ids)\n")
    (tmp_path / "v1.b.log").write_text("/c/b.mp4: 1000 frames, 1500 rows -> o.csv  (26.0 fps, 9 track ids)\n")
    (tmp_path / "v2.a.log").write_text("/c/a.mp4: 1000 frames, 20000 rows -> o.csv  (99.0 fps, 9 track ids)\n")
    s = tr.throughput(tmp_path, "v1", tmp_path / "none")
    assert [r["fps"] for r in s["by_clip"]] == [14.0, 26.0]
    assert s["clips_mostly_plays_fps_range"] == [14.0, 14.0]


def test_play_logs_are_split_by_game(tmp_path):
    plays = [{"play_type": "pass", "found": {"QB": 7}, "value": 1.0, "numbers": {"A": 1, "B": 2}},
             {"play_type": "run", "found": {}, "numbers": {}},
             {"play_type": "no_play"}]
    (tmp_path / "live-02.plays.json").write_text(json.dumps(plays))
    (tmp_path / "live-06.plays.json").write_text(json.dumps(plays[:1]))
    c = tr.charting(tmp_path)
    assert c["by_game"]["built on"]["plays"] == 2 and c["by_game"]["built on"]["quarterback named"] == 1
    assert c["by_game"]["built on"]["players named by number, a play"] == 1.0
    assert c["by_game"]["not trained on"]["passes valued"] == 1
    assert c["total"]["plays"] == 3


def test_nothing_on_disk_writes_empty_sections(tmp_path):
    out = tmp_path / "tracking.json"
    tr.main(["--root", str(tmp_path), "--out", str(out)])
    doc = json.loads(out.read_text())
    assert doc["hand_labelled"] == {} and doc["detector_baseline"] == {} and doc["charting"] == {} and doc["throughput"] == {}
