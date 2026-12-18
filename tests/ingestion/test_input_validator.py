"""Unit tests for the 5-Gate Video Input Pre-Control Validator (`src/ingestion/input_validator.py`)."""

import cv2
import numpy as np

from src.ingestion.input_validator import VideoInputValidator


def _write_synthetic_video(path: str, frames: list, fps: float = 15.0):
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for fr in frames:
        writer.write(fr)
    writer.release()


def _make_clean_tabletop_frame(t_idx: int, w: int = 320, h: int = 180) -> np.ndarray:
    """Renders a realistic synthetic front-view tabletop scene with skin-toned hands and a textured workpiece."""
    frame = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
    # Draw crisp high-contrast rigid workpiece in center (moving slightly across frames)
    ox = int(140 + 8 * np.sin(t_idx * 0.4))
    oy = int(75 + 4 * np.cos(t_idx * 0.4))
    cv2.rectangle(frame, (ox, oy), (ox + 44, oy + 52), (210, 210, 215), -1)
    cv2.rectangle(frame, (ox + 4, oy + 6), (ox + 40, oy + 46), (40, 40, 45), 2)
    cv2.line(frame, (ox + 10, oy + 15), (ox + 34, oy + 38), (20, 20, 20), 2)

    # Draw two skin-toned hands (BGR ~ (130, 165, 215) -> valid YCrCb + HSV skin) entering from lower-left & lower-right
    skin_bgr = (128, 162, 212)
    dx = int(6 * np.sin(t_idx * 0.5))
    cv2.ellipse(frame, (ox - 20 + dx, oy + 42), (24, 34), -15, 0, 360, skin_bgr, -1)
    cv2.ellipse(frame, (ox + 64 - dx, oy + 44), (24, 34), 15, 0, 360, skin_bgr, -1)
    return frame


def test_input_validator_passes_clean_tabletop_clip(tmp_path):
    mp4 = str(tmp_path / "clean_clip.mp4")
    frames = [_make_clean_tabletop_frame(i) for i in range(45)]  # 3.0s at 15fps
    _write_synthetic_video(mp4, frames, fps=15.0)

    report = VideoInputValidator(sample_interval_sec=0.2).validate_video(mp4)
    assert report.passed is True
    assert report.status == "PASSED"
    assert report.score == 1.0
    assert len(report.checks) == 5
    assert all(c.passed for c in report.checks)


def test_input_validator_rejects_scene_cut(tmp_path):
    mp4 = str(tmp_path / "cut_clip.mp4")
    part1 = [_make_clean_tabletop_frame(i) for i in range(25)]
    # Abrupt color-shifted scene cut
    part2 = [np.full((180, 320, 3), (200, 30, 20), dtype=np.uint8) for _ in range(25)]
    _write_synthetic_video(mp4, part1 + part2, fps=15.0)

    report = VideoInputValidator(sample_interval_sec=0.2).validate_video(mp4)
    assert report.passed is False
    assert report.status == "REJECTED"
    shot_chk = next(c for c in report.checks if c.key == "continuous_shot")
    assert shot_chk.passed is False


def test_input_validator_rejects_no_hands_and_too_close(tmp_path):
    # Case 1: Empty dark background (no hands)
    mp4_empty = str(tmp_path / "empty_clip.mp4")
    _write_synthetic_video(mp4_empty, [np.full((180, 320, 3), (30, 30, 35), dtype=np.uint8) for _ in range(35)], fps=15.0)
    rep_empty = VideoInputValidator(sample_interval_sec=0.2).validate_video(mp4_empty)
    assert rep_empty.passed is False
    assert next(c for c in rep_empty.checks if c.key == "hands_present").passed is False

    # Case 2: Extreme macro (skin covers > 75% of frame -> Too Close)
    mp4_close = str(tmp_path / "too_close_clip.mp4")
    skin_full = np.full((180, 320, 3), (128, 162, 212), dtype=np.uint8)
    _write_synthetic_video(mp4_close, [skin_full.copy() for _ in range(35)], fps=15.0)
    rep_close = VideoInputValidator(sample_interval_sec=0.2).validate_video(mp4_close)
    assert rep_close.passed is False
    framing_chk = next(c for c in rep_close.checks if c.key == "hand_scale_framing")
    assert framing_chk.passed is False
    assert "Too Close" in framing_chk.value
