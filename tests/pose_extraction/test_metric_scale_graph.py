"""Unit tests for the global relative metric scale graph (`opsis/metric_scale_graph.py`)."""

from opsis.metric_scale_graph import ScaleNodeInput, solve_scene_relative_scales


def test_scale_graph_propagates_metric_scale_to_covisible_unknown_object():
    # Object A is anchored by hand ruler at 200 mm and spans 20% width (256 px at 1280w).
    # Object B is unknown (default 60 mm prior) and spans 10% width (128 px) on the exact same frames -> ~100 mm!
    node_a = ScaleNodeInput(
        object_id="obj_0",
        prior_dims_mm=[200.0, 100.0, 80.0],
        prior_source="hand_ruler_override",
        prior_confidence=1.0,
        frame_bboxes_norm={
            0: (0.10, 0.30, 0.30, 0.50),
            30: (0.12, 0.30, 0.32, 0.50),
            60: (0.11, 0.30, 0.31, 0.50),
        },
    )
    node_b = ScaleNodeInput(
        object_id="obj_1",
        prior_dims_mm=[60.0, 40.0, 40.0],
        prior_source="default",
        prior_confidence=0.2,
        frame_bboxes_norm={
            0: (0.60, 0.40, 0.70, 0.50),
            30: (0.62, 0.40, 0.72, 0.50),
            60: (0.61, 0.40, 0.71, 0.50),
        },
    )

    solved, audit = solve_scene_relative_scales([node_a, node_b], img_w=1280, img_h=720)
    assert audit["num_nodes"] == 2
    assert audit["num_pairwise_edges"] == 1
    assert 180.0 <= max(solved["obj_0"]) <= 220.0
    # Object B should be pulled significantly upward from 60 mm toward ~100 mm
    assert 85.0 <= max(solved["obj_1"]) <= 115.0
