"""scripts/detector_results.py: boxes are paired with labelled players one to one by IoU."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("detector_results", Path(__file__).parent.parent / "scripts" / "detector_results.py")
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)


def test_iou_of_a_box_with_itself_and_with_a_half_overlap():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=float)
    assert np.allclose(dr.iou(a, b), [[1.0, 50 / 150]])


def test_one_box_cannot_find_two_players():
    boxes = np.array([[0, 0, 10, 10]], dtype=float)
    players = np.array([[0, 0, 10, 10], [1, 0, 11, 10]], dtype=float)
    assert dr.pair(boxes, players) == [(0, 0)]


def test_a_box_on_a_referee_is_counted_apart_from_a_miss():
    boxes = np.array([[0, 0, 10, 10], [100, 0, 110, 10], [200, 0, 210, 10]], dtype=float)
    players = np.array([[0, 0, 10, 10], [300, 0, 310, 10]], dtype=float)
    refs = np.array([[100, 0, 110, 10]], dtype=float)
    assert dr.score_frame(boxes, players, refs) == {"players": 2, "found": 1, "kept": 3, "on_officials": 1}


def test_yolo_labels_become_pixel_boxes(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("0 0.5 0.5 0.1 0.2\n1 0.25 0.25 0.1 0.1\n")
    players, refs = dr.read_labels(p, 1000, 500)
    assert np.allclose(players, [[450, 200, 550, 300]]) and np.allclose(refs, [[200, 100, 300, 150]])
