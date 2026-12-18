"""Unit tests for multi-view contact sheet VLM identification (`opsis/visual_object_identifier.py`)."""

import cv2
import numpy as np

from opsis.visual_object_identifier import build_multiview_contact_sheet


def test_build_multiview_contact_sheet_encodes_valid_jpeg():
    crops = []
    for col in ((220, 40, 40), (40, 200, 40), (40, 40, 220), (200, 180, 40)):
        arr = np.zeros((80, 100, 4), dtype=np.uint8)
        arr[:, :, :3] = col
        arr[:, :, 3] = 255
        crops.append(arr)

    jpeg_bytes = build_multiview_contact_sheet(crops, tile_size=160, max_views=4)
    assert jpeg_bytes is not None and len(jpeg_bytes) > 500
    decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (320, 320, 3)


def test_build_multiview_contact_sheet_empty_returns_none():
    assert build_multiview_contact_sheet([]) is None
