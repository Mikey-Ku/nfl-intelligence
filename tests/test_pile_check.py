"""The label-free pile checks on synthetic plays: no footage."""

import numpy as np

from nfl_intel.pile_check import (
    check_play,
    compare,
    excess_p,
    film_windows,
    number_of,
    passages,
    read_numbers,
    window_speeds,
    _tracks,
)
from nfl_intel.schema import FrameResult, TrackedPlayer

DT = 0.1


def _frames(paths: dict[int, list], piles: dict[int, set] | None = None, t0: float = 0.0) -> list[FrameResult]:
    """paths: slot -> [(x, y), ...] one per frame; piles: slot -> frame indexes in a pile."""
    piles = piles or {}
    n = max(len(p) for p in paths.values())
    out = []
    for k in range(n):
        players = [TrackedPlayer(track_id=slot, team=0, box=(slot * 10.0, 0.0, slot * 10.0 + 8, 20.0), conf=0.9,
                                 foot_px=(0.0, 0.0), field_yd=tuple(path[k]), role="DEF", slot=slot,
                                 pile=k in piles.get(slot, set()))
                   for slot, path in paths.items() if k < len(path)]
        out.append(FrameResult(k, t0 + k * DT, (0, 0), players, shot=1, anchored=True))
    return out


def _walk(start, step, n):
    return [(start[0] + step[0] * k, start[1] + step[1] * k) for k in range(n)]


def test_a_passage_needs_the_slot_seen_clear_on_both_sides():
    frames = _frames({1: _walk((10, 10), (0.2, 0), 40), 2: _walk((20, 20), (0.2, 0), 40)},
                     {1: set(range(10, 20)), 2: set(range(30, 40))})
    got = passages(_tracks(frames, snap=0.0))
    assert [(p.slot, round(p.t_in, 1), round(p.t_out, 1)) for p in got] == [(1, 0.9, 2.0)]   # slot 2 ends in its pile


def test_window_speeds_measure_over_a_quarter_second():
    t = np.arange(0, 1.0, 0.04)
    xy = np.stack([t * 5.0, np.zeros_like(t)], 1)        # 5 yd/s
    speeds = window_speeds(t, xy)
    assert speeds and all(abs(s - 5.0) < 1e-6 for s in speeds)


def test_a_slot_that_jumps_men_at_the_exit_is_flagged_and_a_clean_one_is_not():
    clean = _walk((10, 10), (0.5, 0), 50)                            # 5 yd/s throughout
    jumped = _walk((30, 10), (0.5, 0), 25) + _walk((30 + 0.5 * 25 + 4, 14), (0.5, 0), 25)   # comes out 5+ yd away
    frames = _frames({1: clean, 2: jumped}, {1: set(range(20, 25)), 2: set(range(20, 25))})
    play = check_play(frames, {"snap": 0.0, "shot": 1}, "synthetic")
    assert len(play.passages) == 2
    by_slot = dict(zip([p.slot for p in play.passages], play.exit_speed))
    assert by_slot[1] < 11 < by_slot[2]
    assert max(play.open_speed) < 11


def test_number_of_asks_what_assign_asks_at_the_sure_level():
    s = np.zeros(100)
    s[12] = 3.0
    s[21] = 1.0
    assert number_of(s, "sure") == 12
    s[21] = 2.0                                          # runner-up too close
    assert number_of(s, "sure") is None
    assert number_of(s, "any") == 12
    assert number_of(None, "any") is None


def test_compare_counts_same_different_one_side_neither():
    one = np.zeros(100)
    one[7] = 3.0
    other = np.zeros(100)
    other[8] = 3.0
    score = {"a1": one, "b1": one, "a2": one, "b2": other, "a3": one}
    got = compare(score, [("a1", "b1"), ("a2", "b2"), ("a3", "b3"), ("a4", "b4")])
    assert got == {"same": 1, "different": 1, "one_side": 1, "neither": 1}


def test_excess_p_is_small_only_when_the_pile_disagrees_more():
    lots = {"same": 5, "different": 25, "one_side": 0, "neither": 0}
    few = {"same": 25, "different": 5, "one_side": 0, "neither": 0}
    assert excess_p(lots, few) < 0.001
    assert excess_p(few, lots) > 0.9
    assert excess_p({"same": 0, "different": 0, "one_side": 3, "neither": 1}, few) is None


class _Reader:
    """Reads the number painted into the box's slot: slot 1 is #11, slot 2 is #22."""

    def read(self, image, boxes):
        probs = np.zeros((len(boxes), 100))
        for i, b in enumerate(boxes):
            probs[i, int(b[0] // 10) * 11] = 1.0
        return np.arange(len(boxes)), probs, np.zeros(len(boxes))


def test_film_windows_and_reads_find_the_number_on_each_side_of_a_pile():
    frames = _frames({1: _walk((10, 10), (0.2, 0), 80), 2: _walk((20, 20), (0.2, 0), 80)},
                     {1: set(range(30, 40))}, t0=-1.5)
    passage_w, control_w = film_windows(frames, {"snap": 0.0, "shot": 1}, "synthetic", span=1.0)
    assert len(passage_w) == 2 and all(w.boxes for w in passage_w.values())
    assert {k[2] for k in control_w} == {2}               # slot 1 has a pile inside its control stretch
    windows = passage_w | control_w
    wanted = sorted({i for w in windows.values() for i in w.boxes})
    score = read_numbers(windows, ((i, None) for i in wanted), _Reader())
    pairs = [(k, k[:4] + ("out",)) for k in passage_w if k[4] == "in"]
    assert compare(score, pairs) == {"same": 1, "different": 0, "one_side": 0, "neither": 0}
    assert number_of(score[next(k for k in passage_w if k[4] == "out")]) == 11
