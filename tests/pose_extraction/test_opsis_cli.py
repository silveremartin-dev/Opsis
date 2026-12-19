"""Unit tests for Opsis CLI cross-cut Re-ID and Object Solver invariants."""

from scripts.opsis_cli import reidentify_objects_across_cuts
from src.pose_extraction.object_solver import ObjectTrack, ObjectObservation, arbitrate_metric_object_dims


def test_reidentify_objects_across_cuts_merges_same_family():
    tr1 = ObjectTrack(
        track_id="obj_0",
        label="American Lock A1106 Aluminum Padlock",
        is_manipulated=True,
        held_by="RH",
        frame_appear=0,
        frame_disappear=300,
        t_appear_sec=0.0,
        t_disappear_sec=10.0,
        motion_energy=0.04,
        harvested_views=[ObjectObservation(0, 0.0, (0.3, 0.3, 0.6, 0.6), 0.09, 1.0, 100.0, 0.1, "RH", 1.0)],
    )
    tr2 = ObjectTrack(
        track_id="obj_0",
        label="Red Safety Padlock",
        is_manipulated=True,
        held_by="RH",
        frame_appear=10,
        frame_disappear=250,
        t_appear_sec=0.33,
        t_disappear_sec=8.33,
        motion_energy=0.05,
        harvested_views=[
            ObjectObservation(20, 0.66, (0.3, 0.3, 0.6, 0.6), 0.09, 1.2, 120.0, 0.1, "RH", 1.2),
            ObjectObservation(90, 3.0, (0.3, 0.3, 0.6, 0.6), 0.09, 0.8, 130.0, 0.1, "RH", 1.3),
        ],
    )
    tr3 = ObjectTrack(
        track_id="obj_1",
        label="Cardboard Gift Box",
        is_manipulated=False,
        held_by="TABLETOP",
        frame_appear=0,
        frame_disappear=200,
        t_appear_sec=0.0,
        t_disappear_sec=6.66,
        motion_energy=0.0,
        harvested_views=[ObjectObservation(5, 0.16, (0.1, 0.1, 0.5, 0.5), 0.16, 1.0, 90.0, 0.0, "NONE", 0.9)],
    )

    merged = reidentify_objects_across_cuts([
        {"shot_id": "video_shot1", "tracks": [tr1]},
        {"shot_id": "video_shot2", "tracks": [tr2, tr3]},
    ])
    assert len(merged) == 2
    by_fam = {m["family"]: m for m in merged}
    assert "padlock" in by_fam
    assert len(by_fam["padlock"]["shots"]) == 2
    assert by_fam["padlock"]["total_harvested_views"] == 3
    assert "box_container" in by_fam


def test_hand_ruler_arbitrator_available_in_opsis():
    obs = [ObjectObservation(0, 0.0, (0.375, 0.35, 0.625, 0.55), 0.05, 2.2, 150.0, 0.1, "BIMANUAL", 1.0)]
    tr = ObjectTrack("obj_0", "box", True, "BIMANUAL", 0, 0, 0.0, 0.0, 0.05, observations=obs)
    rh_3d = [[[0.0, 0.0, 600.0] for _ in range(21)]]
    dims, info = arbitrate_metric_object_dims(tr, rh_3d, None, fx=960.0, fy=960.0, img_w=1280, img_h=720, vlm_or_catalog_dims_mm=[91.0, 26.0, 18.0])
    assert info["source"] == "hand_ruler_override"
    assert 190.0 <= dims[0] <= 210.0


def test_reconstruct_object_3d_with_plugins_signature():
    import inspect
    from opsis.object_3d_plugins import reconstruct_object_3d_with_plugins

    params = list(inspect.signature(reconstruct_object_3d_with_plugins).parameters.keys())
    assert params == ["bgr_frame", "obj_mask", "target_dims_mm", "out_obj_path", "object_name", "plugin_mode"]


def test_staged_batch_gpu_unload_hooks_callable():
    from opsis.florence2_detector import unload_florence2
    from opsis.grounded_sam2_detector import unload_depth_pro
    from opsis.multiview_geometry import unload_multiview_models
    from opsis.object_3d_plugins import unload_3d_plugins
    from opsis.segmentation_backends import unload_segmentation_models
    from opsis.visual_reid import unload_dinov2

    for fn in (
        unload_segmentation_models,
        unload_depth_pro,
        unload_multiview_models,
        unload_3d_plugins,
        unload_florence2,
        unload_dinov2,
    ):
        fn()


def test_opsis_fingerprint_is_deterministic_and_sensitive_to_flags():
    from scripts.opsis_cli import compute_opsis_fingerprint

    fp1 = compute_opsis_fingerprint(has_hands=True, use_gpu=True, object_3d_plugin="hunyuan3d")
    fp2 = compute_opsis_fingerprint(has_hands=True, use_gpu=True, object_3d_plugin="hunyuan3d")
    fp3 = compute_opsis_fingerprint(has_hands=False, use_gpu=True, object_3d_plugin="hunyuan3d")
    assert len(fp1) == 16
    assert fp1 == fp2
    assert fp1 != fp3
