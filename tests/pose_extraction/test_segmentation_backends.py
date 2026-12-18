"""Unit tests for semantic hand masking and foreground cutout refinement (`opsis/segmentation_backends.py`)."""

import numpy as np

from opsis.segmentation_backends import compute_semantic_hand_mask, refine_object_cutout_rgba


def test_semantic_hand_mask_disabled_when_no_hands():
    # Warm cardboard/brass BGR image must NOT be masked when has_hands=False
    bgr = np.full((120, 160, 3), (85, 145, 200), dtype=np.uint8)
    mask, backend = compute_semantic_hand_mask(bgr, has_hands=False)
    assert backend == "disabled_no_hands"
    assert int(np.count_nonzero(mask)) == 0


def test_semantic_hand_mask_uses_landmarks_hull_when_provided():
    bgr = np.zeros((120, 160, 3), dtype=np.uint8)
    # 21 synthetic hand landmarks clustered around the center
    rh_2d = [[0.45 + 0.01 * (i % 5), 0.45 + 0.02 * (i // 5)] for i in range(21)]
    mask, backend = compute_semantic_hand_mask(bgr, has_hands=True, rh_2d=rh_2d)
    assert backend == "hand_landmarks_hull"
    assert int(np.count_nonzero(mask)) > 100


def test_refine_object_cutout_rgba_preserves_shape():
    rgba = np.full((64, 64, 4), 200, dtype=np.uint8)
    out, _ = refine_object_cutout_rgba(rgba, use_gpu=False)
    assert out.shape == (64, 64, 4)
