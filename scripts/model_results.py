"""Write the trained models' held-out scores to docs/results/models.json, each beside its baseline
and sample size, and print the same as a Markdown table for docs/SHOWCASE.md.

The models themselves stay out of the repository (they are trained on Big Data Bowl data, which
is not redistributed); this file is the committed record of how well they did. It reads the
scores the training commands saved with each model (`nfl value-train`, `nfl coverage-train`).
With the Big Data Bowl set on disk it also scores the saved catch model again on the held-out
weeks, for its calibration, which training prints but does not save.

    uv run python scripts/model_results.py
    uv run python scripts/model_results.py --models ../NFL-Intelligence/models --data ../NFL-Intelligence/data/bdb/2026-prediction
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "models.json"


def _weeks(w) -> str:
    w = list(w)
    return f"2023 weeks {w[0]}-{w[-1]}"


def pass_value(meta: dict) -> list[dict]:
    t = meta["test"]
    split = {"trained_on": _weeks(meta["train_weeks"]), "tested_on": _weeks(meta["test_weeks"]), "plays": t["plays"]}
    return [
        {"model": "catch", "metric": "AUC", "value": round(t["auc"], 3), "baseline": 0.5,
         "baseline_is": "a coin flip", **split, "command": "nfl value-train"},
        {"model": "catch", "metric": "log loss", "value": round(t["log_loss"], 3), "baseline": round(t["log_loss_baseline"], 3),
         "baseline_is": f"always the average catch rate, {t['catch_rate']:.1%}", **split, "command": "nfl value-train"},
        {"model": "catch", "metric": "Brier score", "value": round(t["brier"], 3), "baseline": round(t["brier_baseline"], 3),
         "baseline_is": "always the average catch rate", **split, "command": "nfl value-train"},
        {"model": "yards on a catch", "metric": "mean absolute error, yd", "value": round(t["yards_mae"], 2),
         "baseline": round(t["yards_mae_baseline"], 2), "baseline_is": "always the median gain", **split,
         "plays": round(t["plays"] * t["catch_rate"]), "plays_note": "the completed passes among the held-out plays",
         "command": "nfl value-train"},
    ]


def coverage(meta: dict) -> list[dict]:
    rep = meta["report"]
    rows = []
    for r in rep["by_time"]:
        when = "at the snap" if r["seconds"] == 0 else f"{r['seconds']:g} s after the snap"
        split = {"trained_on": "2023 weeks 1-14", "tested_on": "2023 weeks 15-18", "plays": r["plays"], "when": when,
                 "command": "nfl coverage-train"}
        rows.append({"model": "man or zone", "metric": "accuracy", "value": round(r["man_zone_accuracy"], 3),
                     "baseline": round(r["man_zone_baseline"], 3), "baseline_is": "always zone", **split})
        rows.append({"model": "coverage shell", "metric": "accuracy", "value": round(r["shell_accuracy"], 3),
                     "baseline": round(r["shell_baseline"], 3), "baseline_is": "always the most common shell", **split})
    return rows


def calibration(model_path: Path, data: Path, outcomes: Path) -> dict:
    """The saved catch model scored again on the held-out weeks: predicted against actual catch rate in five bins."""
    from nfl_intel.value import PassValueModel
    from nfl_intel.value_train import TEST_WEEKS, evaluate, throw_rows

    model = PassValueModel.load(model_path)
    X, caught, yards, _ = throw_rows(TEST_WEEKS, data, outcomes)
    r = evaluate(model, X, caught, yards)
    bins = [{"predicted": round(p, 3), "actual": round(a, 3), "plays": n} for p, a, n in r["calibration"]]
    return {"model": "catch", "metric": "calibration, worst of five bins", "plays": r["plays"],
            "value": round(max(abs(b["predicted"] - b["actual"]) for b in bins), 3),
            "baseline_is": "perfect: predicted and actual catch rate agree in every fifth of the predictions",
            "auc_rescored": round(r["auc"], 3), "bins": bins, "tested_on": _weeks(TEST_WEEKS), "command": "scripts/model_results.py"}


SHOWN = ("at the snap", "2 s after the snap")      # the table shows these two; the JSON has every moment


def yards_by_rank(by_play: dict[int, list[tuple[float, bool]]], gained: list[float]) -> dict[str, list[float]]:
    """Each play's yards gained, filed under where its target ranked by expected yards: 1, 2 or 3+."""
    groups: dict[str, list[float]] = {"1": [], "2": [], "3+": []}
    for i, opts in by_play.items():
        order = sorted(opts, key=lambda o: -o[0])
        rank = next(k for k, o in enumerate(order, 1) if o[1])
        groups["1" if rank == 1 else "2" if rank == 2 else "3+"].append(gained[i])
    return groups


def option_ranks(model_path: Path, data: Path, outcomes: Path) -> list[dict]:
    """Yards gained when the quarterback threw to the model's option 1, 2 or 3+ at the throw, on the
    held-out weeks: every receiver scored at the throw, the real target ranked among them by
    expected yards. Incompletions count as 0 yards, as in the play-by-play."""
    import numpy as np

    from nfl_intel.bdb import HZ, iter_plays, load_outcomes
    from nfl_intel.value import PassValueModel, receiver_features, velocities
    from nfl_intel.value_train import TEST_WEEKS

    model = PassValueModel.load(model_path)
    outs = load_outcomes(outcomes)
    rows, keys, gained = [], [], []
    for week in TEST_WEEKS:
        for play in iter_plays(week, data, outs):
            if play.qb < 0 or play.target < 0 or play.yards is None or len(play.xy) < 3 or play.target not in play.receivers:
                continue
            t = len(play.xy) - 1
            v = velocities(play.xy, HZ)
            for r in play.receivers:
                rows.append(receiver_features(play.xy[t], v[t], r, play.qb, play.defenders, play.los, t / HZ))
                keys.append((len(gained), r == play.target))
            gained.append(float(play.yards))
    p, y = model.score(np.array(rows))
    expected = p * y
    by_play: dict[int, list[tuple[float, bool]]] = {}
    for (i, is_target), e in zip(keys, expected):
        by_play.setdefault(i, []).append((float(e), is_target))
    groups = yards_by_rank(by_play, gained)
    every = [g for v in groups.values() for g in v]
    return [{"model": "catch and yards", "metric": f"yards gained, threw to option {k}", "value": round(float(np.mean(v)), 1),
             "baseline": round(float(np.mean(every)), 1), "baseline_is": "every held-out throw", "plays": len(v),
             "tested_on": _weeks(TEST_WEEKS), "command": "scripts/model_results.py"} for k, v in groups.items() if v]


def table(rows: list[dict]) -> str:
    out = ["| Model | Measure | Result | Baseline | Held-out plays |", "|---|---|---|---|---|"]
    for r in rows:
        if "bins" in r or r.get("when", SHOWN[0]) not in SHOWN:
            continue
        pct = r["metric"] == "accuracy"
        f = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:.1f}") if r["metric"].startswith("yards gained") else (lambda x: f"{x:g}")
        what = r["metric"] + (f", {r['when']}" if "when" in r else "")
        out.append(f"| {r['model']} | {what} | {f(r['value'])} | {f(r['baseline'])}, {r['baseline_is']} | {r['plays']:,} |")
    cal = next((r for r in rows if "bins" in r), None)
    if cal:
        out.append(f"| catch | calibration, worst of five bins | off by {cal['value'] * 100:.1f} points | 0, {cal['baseline_is'].split(':')[0]} | {cal['plays']:,} |")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default=str(ROOT / "models"), help="folder with pass_value.pkl and coverage.pkl")
    ap.add_argument("--data", default=str(ROOT / "data" / "bdb" / "2026-prediction"), help="Big Data Bowl set, for calibration")
    ap.add_argument("--outcomes", default=None, help="2023 play-by-play (default: data/nflverse beside --data)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)

    models = Path(a.models)
    rows = []
    with open(models / "pass_value.pkl", "rb") as f:
        rows += pass_value(pickle.load(f)["meta"])
    with open(models / "coverage.pkl", "rb") as f:
        rows += coverage(pickle.load(f)["meta"])
    data = Path(a.data)
    outcomes = Path(a.outcomes) if a.outcomes else data.parent.parent / "nflverse" / "play_by_play_2023.parquet"
    if data.exists() and outcomes.exists():
        rows.append(calibration(models / "pass_value.pkl", data, outcomes))
        rows += option_ranks(models / "pass_value.pkl", data, outcomes)
    else:
        print(f"no Big Data Bowl set at {data}: calibration not scored")

    doc = {"about": "Held-out scores of the models behind the plus/minus and the coverage read, trained and tested on "
                    "NFL Big Data Bowl 2026 tracking (2023 season). Written by scripts/model_results.py.",
           "results": rows}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(table(rows))
    cal = next((r for r in rows if "bins" in r), None)
    if cal:
        print(f"\ncatch model calibration on {cal['plays']:,} plays: worst bin off by {cal['value']:.1%}; AUC rescored {cal['auc_rescored']}")
        print("  " + "  ".join(f"{b['predicted']:.0%}->{b['actual']:.0%} ({b['plays']})" for b in cal["bins"]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
