"""
Unit and Integration Tests for Automated Video Intake Slicer (`tests/ingestion/test_automated_slicer.py`).
Verifies AGENTS.md Directives:
- Automated cut detection via histogram correlation.
- Active hand manipulation intake filter (>= 65% threshold).
- Rejection of non-hand / static video (Grade F).
- Multi-shot slicing and metadata JSON generation.
"""

import json
import os
import cv2
import numpy as np
import pytest

from src.ingestion.automated_slicer import AutomatedVideoSlicer, CandidateShot, VideoIntakeReport


@pytest.fixture
def synthetic_no_hands_video(tmp_path):
    """Creates a synthetic video without hands (e.g., watch/static tabletop)."""
    v_path = str(tmp_path / "static_watch_no_hands.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 30.0
    w, h = 320, 180
    out = cv2.VideoWriter(v_path, fourcc, fps, (w, h))

    # 180 frames (6s) of static dark gray background with small rotating disc (watch)
    for i in range(180):
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        # Metallic dial center
        cv2.circle(frame, (160, 90), 35, (120, 120, 120), -1)
        # Hand indicator
        angle = i * (2 * np.pi / 60)
        x2 = int(160 + 25 * np.cos(angle))
        y2 = int(90 + 25 * np.sin(angle))
        cv2.line(frame, (160, 90), (x2, y2), (200, 200, 200), 2)
        out.write(frame)

    out.release()
    return v_path


@pytest.fixture
def synthetic_manipulation_video(tmp_path):
    """Creates a synthetic video with active bimanual hand manipulation."""
    v_path = str(tmp_path / "bimanual_action.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 30.0
    w, h = 320, 180
    out = cv2.VideoWriter(v_path, fourcc, fps, (w, h))

    # 210 frames (7s) with skin-toned ellipses (hands) moving in the center
    # Skin color in BGR: approximately B=120, G=150, R=210 (YCrCb ~ 150, 150, 105)
    skin_bgr = (110, 150, 215)
    for i in range(210):
        frame = np.full((h, w, 3), 50, dtype=np.uint8)
        # Workpiece in center
        cv2.rectangle(frame, (145, 75), (175, 115), (70, 130, 180), -1)

        # Left hand cradling
        lh_x = int(120 + 3 * np.sin(i / 15.0))
        cv2.ellipse(frame, (lh_x, 100), (28, 20), 10, 0, 360, skin_bgr, -1)

        # Right hand manipulating tool
        rh_x = int(200 + 8 * np.sin(i / 10.0))
        rh_y = int(95 + 4 * np.cos(i / 10.0))
        cv2.ellipse(frame, (rh_x, rh_y), (25, 18), -15, 0, 360, skin_bgr, -1)

        out.write(frame)

    out.release()
    return v_path


def test_automated_slicer_rejects_no_hands(synthetic_no_hands_video):
    """Verifies that videos without hands (like Watch Zodiac) are rejected with Grade F."""
    slicer = AutomatedVideoSlicer(sample_interval_sec=0.5, min_shot_duration_sec=4.0)
    report = slicer.scan_video(synthetic_no_hands_video)

    assert report.total_duration_sec >= 5.5
    assert report.accepted_shots_count == 0
    assert report.rejected_shots_count >= 1

    rejected_shot = report.candidate_shots[0]
    assert not rejected_shot.is_accepted
    assert rejected_shot.grade == "F"
    assert "Active hand manipulation ratio" in rejected_shot.rejection_reason


def test_automated_slicer_accepts_continuous_manipulation(synthetic_manipulation_video, tmp_path):
    """Verifies that continuous bimanual manipulation is accepted and cleanly sliced."""
    slicer = AutomatedVideoSlicer(sample_interval_sec=0.5, min_shot_duration_sec=4.0, min_hand_ratio=0.60)
    report = slicer.scan_video(synthetic_manipulation_video)

    assert report.total_duration_sec >= 6.5
    assert report.accepted_shots_count >= 1

    accepted_shot = next(s for s in report.candidate_shots if s.is_accepted)
    assert accepted_shot.grade in ("A+", "A", "B")
    assert accepted_shot.hand_presence_ratio >= 0.60
    assert accepted_shot.rejection_reason is None

    # Slice and export
    out_dir = str(tmp_path / "sliced_clips")
    extracted = slicer.slice_candidate_shots(synthetic_manipulation_video, report, out_dir)
    assert len(extracted) >= 1
    assert os.path.isfile(extracted[0])

    json_path = extracted[0].replace(".mp4", ".json")
    assert os.path.isfile(json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["grade"] == accepted_shot.grade
    assert meta["auto_sliced"] is True
    assert "t_start" in meta and "t_end" in meta
