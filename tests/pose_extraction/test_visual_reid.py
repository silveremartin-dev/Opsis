"""Unit tests for cross-cut multimodal visual Re-ID (`opsis/visual_reid.py`)."""

import numpy as np

from opsis.object_solver import ObjectObservation, ObjectTrack
from opsis.visual_reid import compute_object_visual_embedding, cosine_similarity, reidentify_objects_multimodal


def _solid_rgba(r: int, g: int, b: int, w: int = 64, h: int = 64) -> np.ndarray:
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :, 0] = r
    arr[:, :, 1] = g
    arr[:, :, 2] = b
    arr[:, :, 3] = 255
    return arr


def test_visual_embedding_discriminates_colors_and_reids_across_cuts():
    red_a = _solid_rgba(220, 30, 30)
    red_b = _solid_rgba(215, 35, 35)
    blue_c = _solid_rgba(30, 50, 225)

    emb_ra, b1 = compute_object_visual_embedding([red_a], use_gpu=False)
    emb_rb, _ = compute_object_visual_embedding([red_b], use_gpu=False)
    emb_bc, _ = compute_object_visual_embedding([blue_c], use_gpu=False)
    assert b1 == "hsv_lab_shape"
    assert cosine_similarity(emb_ra, emb_rb) > 0.90
    assert cosine_similarity(emb_ra, emb_bc) < 0.50

    tr1 = ObjectTrack(
        "obj_0", "Red Aluminum Padlock", True, "RH", 0, 120, 0.0, 4.0, 0.05,
        harvested_views=[ObjectObservation(10, 0.3, (0.3, 0.3, 0.6, 0.6), 0.09, 1.0, 100.0, 0.1, "RH", 1.0, crop_rgba=red_a)],
        dims_mm=[45.0, 20.0, 75.0],
    )
    tr2 = ObjectTrack(
        "obj_0", "Red Safety Lock", True, "RH", 5, 150, 0.2, 5.0, 0.04,
        harvested_views=[ObjectObservation(20, 0.7, (0.3, 0.3, 0.6, 0.6), 0.09, 1.0, 110.0, 0.1, "RH", 1.1, crop_rgba=red_b)],
        dims_mm=[48.0, 22.0, 78.0],
    )
    # Different metric size (>2x) + blue color should NEVER merge with red padlock
    tr3 = ObjectTrack(
        "obj_1", "Blue Storage Box", False, "TABLETOP", 0, 150, 0.0, 5.0, 0.0,
        harvested_views=[ObjectObservation(15, 0.5, (0.1, 0.1, 0.7, 0.7), 0.36, 1.0, 90.0, 0.0, "NONE", 0.9, crop_rgba=blue_c)],
        dims_mm=[240.0, 150.0, 120.0],
    )

    merged, backend = reidentify_objects_multimodal([
        {"shot_id": "yt_VID1_shot1", "tracks": [tr1]},
        {"shot_id": "yt_VID1_shot2", "tracks": [tr2, tr3]},
    ], use_gpu=False)
    assert backend == "hsv_lab_shape"
    assert len(merged) == 2
    assert max(len(m["shots"]) for m in merged) == 2


def test_reid_never_merges_distinct_parent_videos():
    tr_a = ObjectTrack("obj_0", "scene_object_0", True, "RH", 0, 100, 0.0, 3.0, 0.05)
    tr_b = ObjectTrack("obj_0", "scene_object_0", True, "RH", 0, 100, 0.0, 3.0, 0.05)
    merged, _ = reidentify_objects_multimodal([
        {"shot_id": "yt_VIDEO_A_shot1", "tracks": [tr_a]},
        {"shot_id": "yt_VIDEO_B_shot1", "tracks": [tr_b]},
    ], use_gpu=False)
    assert len(merged) == 2
