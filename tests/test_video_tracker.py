"""Unit tests for continuous frame-by-frame video tracking (`opsis/video_tracker.py`)."""

import cv2
import numpy as np

from opsis.object_solver import ObjectTrack
from opsis.video_tracker import _interpolate_dense_bboxes, track_batch_continuously


def test_interpolate_dense_bboxes_linear():
    sparse = {0: (0.1, 0.2, 0.3, 0.4), 4: (0.5, 0.2, 0.7, 0.4)}
    dense = _interpolate_dense_bboxes(sparse, n_frames=5)
    assert set(dense.keys()) == {0, 1, 2, 3, 4}
    assert abs(dense[2][0] - 0.3) < 1e-4
    assert abs(dense[2][2] - 0.5) < 1e-4


def test_track_batch_continuously_moving_object(tmp_path):
    """Creates a synthetic video with a textured rigid box moving right and verifies continuous tracking."""
    mp4_path = str(tmp_path / "moving_box.mp4")
    w, h, n_frames = 320, 240, 18
    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    rng = np.random.RandomState(42)
    patch = rng.randint(40, 230, size=(60, 80, 3), dtype=np.uint8)
    for f in range(n_frames):
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        x0 = 40 + f * 6
        y0 = 90
        frame[y0 : y0 + 60, x0 : x0 + 80] = patch
        writer.write(frame)
    writer.release()

    tr = ObjectTrack(
        track_id="obj_0",
        label="test_box",
        is_manipulated=True,
        held_by="TABLETOP",
        frame_appear=0,
        frame_disappear=n_frames - 1,
        t_appear_sec=0.0,
        t_disappear_sec=1.2,
        motion_energy=0.1,
    )
    # Seed at middle frame (f=9 -> x0=94..174)
    tr.best_frame_idx = 9
    tr.best_bbox = [94, 90, 174, 150]

    states = [{"mp4": mp4_path, "clip_id": "moving_box", "w": w, "h": h, "fps": 15.0, "n_frames": n_frames, "tracks": [tr]}]
    backend = track_batch_continuously(states, has_hands=False, use_gpu=False, flow_stride_frames=2)

    assert backend == "lk_optical_flow"
    assert hasattr(tr, "frame_bboxes_norm")
    assert len(tr.frame_bboxes_norm) >= 14
    # Object moved right from frame 0 to frame 16
    first_f = min(tr.frame_bboxes_norm.keys())
    last_f = max(tr.frame_bboxes_norm.keys())
    cx_first = 0.5 * (tr.frame_bboxes_norm[first_f][0] + tr.frame_bboxes_norm[first_f][2])
    cx_last = 0.5 * (tr.frame_bboxes_norm[last_f][0] + tr.frame_bboxes_norm[last_f][2])
    assert cx_last > cx_first + 0.15, f"Expected rightward motion, got {cx_first:.3f} -> {cx_last:.3f}"
    assert len(tr.harvested_views) >= 2
