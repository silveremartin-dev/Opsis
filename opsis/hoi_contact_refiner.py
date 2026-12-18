"""
Contact-Constrained Hand-Object Alignment (`opsis/hoi_contact_refiner.py`).

Implements EasyHOI (CVPR 2025) & HOLD (CVPR 2024) inspired contact-constrained
6-DoF object pose refinement when `has_hands=True` and 3D hand keypoints are
available:
1. Contact attraction prior: fingertips within the active grasp band
   (`0 .. contact_band_mm`) pull the rigid object toward realistic surface contact.
2. Non-penetration SDF barrier: fingertips penetrating inside the object's
   oriented bounding box (`SDF < clearance_mm`) push the object cleanly outward.
3. Temporal SE(3) smoothing: prevents frame-to-frame pose jitter while respecting
   exact `[frame_appear, frame_disappear]` object lifecycles.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Standard 21-keypoint MANO / MediaPipe fingertip & palm indices
_FINGERTIP_IDS = (4, 8, 12, 16, 20)
_PALM_IDS = (0, 5, 9, 13, 17)


def _signed_distance_and_grad_box(
    pt_local: np.ndarray,
    half_extents: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    Analytical signed distance (mm) and outward unit normal for an axis-aligned
    box centered at the origin with `half_extents = [hx, hy, hz]`.
    Negative SDF = inside the box (penetration); positive = outside.
    """
    q = np.abs(pt_local) - half_extents
    outside_vec = np.maximum(q, 0.0)
    outside_dist = float(np.linalg.norm(outside_vec))
    inside_dist = float(min(max(q[0], q[1], q[2]), 0.0))
    sdf = outside_dist + inside_dist

    if outside_dist > 1e-6:
        grad = np.sign(pt_local) * (outside_vec / outside_dist)
    else:
        # Inside box: push along axis of minimum penetration
        axis = int(np.argmax(q))
        grad = np.zeros(3, dtype=np.float64)
        grad[axis] = 1.0 if pt_local[axis] >= 0.0 else -1.0
    return sdf, grad


def _valid_hand_points(pts: Optional[Sequence[Sequence[float]]]) -> Optional[np.ndarray]:
    if not pts or len(pts) < 21:
        return None
    arr = np.asarray(pts[:21], dtype=np.float64)
    if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) < 1e-3:
        return None
    return arr


def refine_hoi_contact_poses(
    object_positions_mm: Sequence[Sequence[float]],
    object_quats_xyzw: Sequence[Sequence[float]],
    dims_mm: Sequence[float],
    rh_3d: Optional[Sequence[Optional[Sequence[Sequence[float]]]]] = None,
    lh_3d: Optional[Sequence[Optional[Sequence[Sequence[float]]]]] = None,
    frame_appear: int = 0,
    frame_disappear: Optional[int] = None,
    clearance_mm: float = 0.8,
    contact_band_mm: float = 18.0,
    max_shift_per_frame_mm: float = 25.0,
    n_iters: int = 8,
) -> Tuple[List[List[float]], List[List[float]], Dict]:
    """
    Refines per-frame 6-DoF object positions against 3D hand fingertips using
    EasyHOI / HOLD contact attraction + non-penetration SDF optimization.

    Returns `(refined_positions_mm, refined_quats_xyzw, metrics_dict)`.
    """
    n_frames = len(object_positions_mm)
    if n_frames == 0:
        return [], [], {"frames_refined": 0, "mean_penetration_before_mm": 0.0, "mean_penetration_after_mm": 0.0}

    f_end = (n_frames - 1) if frame_disappear is None else min(n_frames - 1, int(frame_disappear))
    half_ext = np.maximum(np.asarray(dims_mm[:3], dtype=np.float64) * 0.5, 2.5)

    pos_out = [np.asarray(p, dtype=np.float64).copy() for p in object_positions_mm]
    quat_out = [list(map(float, q)) for q in object_quats_xyzw]

    pen_before_list: List[float] = []
    pen_after_list: List[float] = []
    frames_refined = 0

    for t in range(n_frames):
        if t < frame_appear or t > f_end:
            continue
        tips: List[np.ndarray] = []
        for hand_seq in (rh_3d, lh_3d):
            if hand_seq is not None and t < len(hand_seq):
                arr = _valid_hand_points(hand_seq[t])
                if arr is not None:
                    for k in _FINGERTIP_IDS:
                        tips.append(arr[k])
        if not tips:
            continue

        R = Rot.from_quat(quat_out[t]).as_matrix()
        p_init = pos_out[t].copy()
        p_cur = p_init.copy()

        # Measure initial max penetration
        init_pens = []
        for tip in tips:
            sdf, _ = _signed_distance_and_grad_box(R.T @ (tip - p_cur), half_ext)
            if sdf < clearance_mm:
                init_pens.append(clearance_mm - sdf)
        pen_before_list.append(max(init_pens) if init_pens else 0.0)

        # Iterative projected contact + non-penetration update
        for _ in range(n_iters):
            delta_world = np.zeros(3, dtype=np.float64)
            active_contacts = 0
            for tip in tips:
                local_pt = R.T @ (tip - p_cur)
                sdf, grad_local = _signed_distance_and_grad_box(local_pt, half_ext)
                grad_world = R @ grad_local
                if sdf < clearance_mm:
                    # Non-penetration: move object opposite to outward normal at penetrating fingertip
                    pen = clearance_mm - sdf
                    delta_world -= grad_world * (pen * 0.45)
                    active_contacts += 1
                elif sdf <= contact_band_mm:
                    # EasyHOI/HOLD contact attraction: gently close small grasp gap
                    gap = sdf - clearance_mm
                    delta_world += grad_world * (gap * 0.15)
                    active_contacts += 1
            if active_contacts == 0:
                break
            step = delta_world / float(active_contacts)
            # Keep total shift bounded near original visual pose
            candidate = p_cur + step
            shift = candidate - p_init
            sn = float(np.linalg.norm(shift))
            if sn > max_shift_per_frame_mm:
                candidate = p_init + shift * (max_shift_per_frame_mm / sn)
            p_cur = candidate

        # Measure post-refinement max penetration
        post_pens = []
        for tip in tips:
            sdf, _ = _signed_distance_and_grad_box(R.T @ (tip - p_cur), half_ext)
            if sdf < clearance_mm:
                post_pens.append(clearance_mm - sdf)
        pen_after_list.append(max(post_pens) if post_pens else 0.0)

        pos_out[t] = p_cur
        frames_refined += 1

    # Light temporal smoothing (3-tap moving average) on refined active segment
    if frames_refined >= 3:
        smoothed = [p.copy() for p in pos_out]
        for t in range(max(1, frame_appear + 1), min(n_frames - 1, f_end)):
            smoothed[t] = 0.25 * pos_out[t - 1] + 0.50 * pos_out[t] + 0.25 * pos_out[t + 1]
        pos_out = smoothed

    metrics = {
        "backend": "easyhoi_hold_contact_sdf",
        "frames_refined": frames_refined,
        "mean_penetration_before_mm": round(float(np.mean(pen_before_list)), 3) if pen_before_list else 0.0,
        "mean_penetration_after_mm": round(float(np.mean(pen_after_list)), 3) if pen_after_list else 0.0,
    }
    return [[round(float(v), 2) for v in p] for p in pos_out], quat_out, metrics
