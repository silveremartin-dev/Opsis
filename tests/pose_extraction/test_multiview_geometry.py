"""Unit tests for multi-view camera-motion / object-rotation inversion (`opsis/multiview_geometry.py`)."""

import numpy as np

from opsis.multiview_geometry import (
    estimate_multiview_orbit_geometry,
    order_crops_for_six_face_baking,
)


def _make_textured_crop(seed: int, w: int = 96, h: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    return np.concatenate([rgb, alpha], axis=2)


def test_multiview_geometry_single_and_multi_crops():
    c0 = _make_textured_crop(1, w=120, h=60)
    c1 = _make_textured_crop(2, w=80, h=60)
    c2 = _make_textured_crop(3, w=60, h=60)

    res1 = estimate_multiview_orbit_geometry([c0], use_gpu=False)
    assert res1.backend == "single_view"
    assert res1.num_views == 1

    res3 = estimate_multiview_orbit_geometry([c0, c1, c2], use_gpu=False, focal_px=960.0)
    assert res3.backend == "opencv_sfm"
    assert res3.num_views == 3
    assert len(res3.view_poses) == 3
    assert res3.estimated_aspect_ratios is not None
    assert len(res3.estimated_aspect_ratios) == 3
    assert res3.coverage_score > 0.0

    slots = order_crops_for_six_face_baking([c0, c1, c2], res3)
    assert len(slots) == 6
    assert all(s is not None for s in slots)
