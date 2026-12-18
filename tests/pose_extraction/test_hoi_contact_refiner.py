"""Unit tests for EasyHOI/HOLD contact-constrained hand-object pose refinement."""

from opsis.hoi_contact_refiner import refine_hoi_contact_poses


def _make_hand_with_tip(tip_xyz):
    pts = [[0.0, 0.0, 200.0] for _ in range(21)]
    pts[4] = list(tip_xyz)
    pts[8] = [tip_xyz[0], tip_xyz[1] + 5.0, tip_xyz[2]]
    return pts


def test_hoi_contact_refiner_reduces_fingertip_penetration():
    # 60x60x60 mm cube centered at [0, 0, 0] -> half-extents [30, 30, 30]
    # Fingertips penetrating 10 mm inside the +X face at x = +20 mm
    positions = [[0.0, 0.0, 0.0] for _ in range(5)]
    quats = [[0.0, 0.0, 0.0, 1.0] for _ in range(5)]
    rh_3d = [_make_hand_with_tip([20.0, 0.0, 0.0]) for _ in range(5)]

    ref_pos, ref_quat, metrics = refine_hoi_contact_poses(
        object_positions_mm=positions,
        object_quats_xyzw=quats,
        dims_mm=[60.0, 60.0, 60.0],
        rh_3d=rh_3d,
        lh_3d=None,
        frame_appear=0,
        frame_disappear=4,
    )
    assert len(ref_pos) == 5
    assert len(ref_quat) == 5
    assert metrics["frames_refined"] == 5
    assert metrics["mean_penetration_before_mm"] > 9.0
    assert metrics["mean_penetration_after_mm"] < metrics["mean_penetration_before_mm"]
    # Object should shift in -X direction to clear the penetrating fingertips
    assert ref_pos[2][0] < -5.0
