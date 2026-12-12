"""scripts/model_results.py: the saved training scores become rows with a baseline and a sample size."""

import importlib.util
import json
import pickle
from pathlib import Path

spec = importlib.util.spec_from_file_location("model_results", Path(__file__).parent.parent / "scripts" / "model_results.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

VALUE = {"train_weeks": list(range(1, 15)), "test_weeks": [15, 16, 17, 18],
         "test": {"plays": 1000, "catch_rate": 0.7, "auc": 0.75, "log_loss": 0.5, "log_loss_baseline": 0.6,
                  "brier": 0.17, "brier_baseline": 0.21, "yards_mae": 4.2, "yards_mae_baseline": 6.8}}
COVERAGE = {"report": {"by_time": [
    {"seconds": 0.0, "plays": 900, "man_zone_accuracy": 0.7, "man_zone_baseline": 0.57, "shell_accuracy": 0.45, "shell_baseline": 0.36},
    {"seconds": 1.0, "plays": 890, "man_zone_accuracy": 0.74, "man_zone_baseline": 0.57, "shell_accuracy": 0.5, "shell_baseline": 0.36},
    {"seconds": 2.0, "plays": 700, "man_zone_accuracy": 0.77, "man_zone_baseline": 0.58, "shell_accuracy": 0.59, "shell_baseline": 0.36}]}}


def test_every_row_has_a_baseline_and_a_sample(tmp_path):
    for name, meta in (("pass_value.pkl", VALUE), ("coverage.pkl", COVERAGE)):
        (tmp_path / name).write_bytes(pickle.dumps({"meta": meta}))
    out = tmp_path / "models.json"
    mr.main(["--models", str(tmp_path), "--data", str(tmp_path / "none"), "--out", str(out)])
    rows = json.loads(out.read_text())["results"]
    assert len(rows) == 4 + 2 * 3
    assert all("baseline" in r and r["plays"] > 0 for r in rows)
    yards = next(r for r in rows if r["model"] == "yards on a catch")
    assert (yards["value"], yards["baseline"], yards["plays"]) == (4.2, 6.8, 700)      # scored on the 70% caught


def test_the_table_shows_the_snap_and_two_seconds_only():
    t = mr.table(mr.coverage(COVERAGE))
    assert "at the snap" in t and "2 s after the snap" in t and "1 s after" not in t
    assert "| man or zone | accuracy, 2 s after the snap | 77.0% | 58.0%, always zone | 700 |" in t


def test_throws_are_filed_by_where_the_target_ranked():
    by_play = {0: [(9.0, True), (4.0, False)], 1: [(9.0, False), (5.0, True), (1.0, False)],
               2: [(9.0, False), (8.0, False), (2.0, True)], 3: [(3.0, False), (6.0, True)]}
    assert mr.yards_by_rank(by_play, [15.0, 0.0, 4.0, 10.0]) == {"1": [15.0, 10.0], "2": [0.0], "3+": [4.0]}
