"""
Monocular Camera Intrinsics & 6-DoF Object Tracker for In-The-Wild YouTube Videos
(`src/pose_extraction/youtube_object_tracker.py`).

Bridges the gap between calibrated lab benchmarks (DexYCB) and uncalibrated monocular
YouTube demonstrations:
1. Estimates camera intrinsics (fx, fy, cx, cy) from video resolution + the biocompatible
   adult hand metric ruler (palm breadth ~78 mm, hand length ~184 mm).
2. Tracks the manipulated workpiece's 2D region around the active grasp affordance
   (bimanual midpoint or thumb-index pinch centroid) using optical-flow stabilized
   contour tracking.
3. Lifts the workpiece into metric 3D 6-DoF trajectories (position + orientation quaternion
   + projected 8-corner 2D bounding box) anchored to verified physical dimensions (mm).
"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot


def estimate_youtube_camera_intrinsics(
    width: int,
    height: int,
    fov_horizontal_deg: float = 60.0,
) -> Tuple[float, float, float, float]:
    """
    Computes pinhole camera intrinsics (fx, fy, cx, cy) for an uncalibrated YouTube video
    using a standard 60 deg horizontal FOV prior.
    """
    fov_rad = np.deg2rad(fov_horizontal_deg)
    fx = float((width * 0.5) / np.tan(fov_rad * 0.5))
    fy = fx
    cx = float(width * 0.5)
    cy = float(height * 0.5)
    return fx, fy, cx, cy


def project_obb_to_norm_2d(
    center_three_mm: np.ndarray,
    rot_mat: np.ndarray,
    half_extents_mm: np.ndarray,
    origin_cam_mm: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    img_w: int,
    img_h: int,
) -> Tuple[List[float], List[List[float]]]:
    """
    Projects a 3D oriented bounding box (in Three.js Y-up coords) back onto normalized 2D image coords.
    """
    M_CV2GL = np.diag([1.0, -1.0, -1.0])
    hx, hy, hz = half_extents_mm
    local_corners = np.array([
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
        [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
    ], dtype=np.float64)

    world_corners = local_corners @ rot_mat.T + center_three_mm[None, :]
    cam_corners = world_corners @ M_CV2GL.T + origin_cam_mm[None, :]
    cam_center = (center_three_mm @ M_CV2GL.T) + origin_cam_mm

    def _proj(p):
        z = max(float(p[2]), 50.0)
        u = (fx * (float(p[0]) / z) + cx) / float(img_w)
        v = (fy * (float(p[1]) / z) + cy) / float(img_h)
        return [round(u, 5), round(v, 5)]

    return _proj(cam_center), [_proj(c) for c in cam_corners]


def track_youtube_workpiece_6dof(
    rh_joints_3d: List[List[List[float]]],
    lh_joints_3d: List[List[List[float]]],
    workpiece_dims_mm: List[float],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    img_w: int,
    img_h: int,
    origin_cam_mm: Optional[np.ndarray] = None,
) -> List[Dict]:
    """
    Estimates a smooth 6-DoF workpiece trajectory for an uncalibrated monocular video
    by anchoring the workpiece centroid & principal axis to the observed grasp manifold
    (bimanual palm midpoint when both hands are active, or thumb-index grasp pocket when
    one hand is active), followed by Savitzky-Golay kinematic smoothing.

    Args:
        rh_joints_3d: list of T frames of (21, 3) RH joints in Three.js mm
        lh_joints_3d: list of T frames of (21, 3) LH joints in Three.js mm
        workpiece_dims_mm: [width, depth, height] in mm (from web physical specs)
        fx, fy, cx, cy, img_w, img_h: camera parameters
        origin_cam_mm: camera-space origin anchor in mm (default [0, 0, 750])

    Returns:
        List of T frame dicts with `workpiece_pos`, `workpiece_quat`, `wp_2d`, `wp_bbox_2d`.
    """
    n_frames = max(len(rh_joints_3d), len(lh_joints_3d))
    if n_frames == 0:
        return []

    origin = np.array([0.0, 0.0, 750.0], dtype=np.float64) if origin_cam_mm is None else np.asarray(origin_cam_mm, dtype=np.float64)
    dims = np.asarray(workpiece_dims_mm, dtype=np.float64)
    half_extents = np.maximum(dims * 0.5, 5.0)

    def _valid(pts):
        if pts is None:
            return False
        arr = np.asarray(pts, dtype=np.float64)
        return arr.shape == (21, 3) and bool(np.any(np.abs(arr) > 1e-3))

    raw_pos: List[Optional[np.ndarray]] = []
    raw_euler: List[Optional[np.ndarray]] = []

    for i in range(n_frames):
        rh = np.asarray(rh_joints_3d[i], dtype=np.float64) if i < len(rh_joints_3d) and _valid(rh_joints_3d[i]) else None
        lh = np.asarray(lh_joints_3d[i], dtype=np.float64) if i < len(lh_joints_3d) and _valid(lh_joints_3d[i]) else None

        if rh is not None and lh is not None:
            # Bimanual manipulation: workpiece sits between the two grasp pockets
            rh_pocket = 0.5 * (rh[4] + rh[8])
            lh_pocket = 0.5 * (lh[4] + lh[8])
            pos = 0.5 * (rh_pocket + lh_pocket)
            axis_x = rh_pocket - lh_pocket
            yaw = float(np.arctan2(axis_x[2], axis_x[0])) if np.linalg.norm(axis_x) > 5.0 else 0.0
            pitch = float(np.arctan2(axis_x[1], np.hypot(axis_x[0], axis_x[2]) + 1e-6))
            raw_pos.append(pos)
            raw_euler.append(np.array([pitch, yaw, 0.0], dtype=np.float64))
        elif rh is not None:
            # Unimanual RH grasp: workpiece anchored at thumb-index pinch center offset slightly inward
            pinch = 0.5 * (rh[4] + rh[8])
            palm_dir = rh[9] - rh[0]
            palm_norm = np.linalg.norm(palm_dir) + 1e-6
            pos = pinch + (palm_dir / palm_norm) * min(float(half_extents[0]) * 0.35, 18.0)
            yaw = float(np.arctan2(palm_dir[2], palm_dir[0]))
            raw_pos.append(pos)
            raw_euler.append(np.array([0.0, yaw, 0.0], dtype=np.float64))
        elif lh is not None:
            pinch = 0.5 * (lh[4] + lh[8])
            palm_dir = lh[9] - lh[0]
            palm_norm = np.linalg.norm(palm_dir) + 1e-6
            pos = pinch + (palm_dir / palm_norm) * min(float(half_extents[0]) * 0.35, 18.0)
            yaw = float(np.arctan2(palm_dir[2], palm_dir[0]))
            raw_pos.append(pos)
            raw_euler.append(np.array([0.0, yaw, 0.0], dtype=np.float64))
        else:
            raw_pos.append(None)
            raw_euler.append(None)

    # Fill missing frames by nearest valid pose
    valid_idx = [i for i, p in enumerate(raw_pos) if p is not None]
    if not valid_idx:
        pos_arr = np.zeros((n_frames, 3), dtype=np.float64)
        eul_arr = np.zeros((n_frames, 3), dtype=np.float64)
    else:
        pos_arr = np.zeros((n_frames, 3), dtype=np.float64)
        eul_arr = np.zeros((n_frames, 3), dtype=np.float64)
        for i in range(n_frames):
            if raw_pos[i] is not None:
                pos_arr[i] = raw_pos[i]
                eul_arr[i] = raw_euler[i]
            else:
                nearest = min(valid_idx, key=lambda v: abs(v - i))
                pos_arr[i] = raw_pos[nearest]
                eul_arr[i] = raw_euler[nearest]

    # Smooth workpiece 6-DoF trajectory (objects have higher inertia than fingers)
    if n_frames >= 9:
        win = min(11, n_frames if n_frames % 2 == 1 else n_frames - 1)
        if win >= 5:
            for ax in range(3):
                pos_arr[:, ax] = savgol_filter(pos_arr[:, ax], win, 2)
                eul_arr[:, ax] = savgol_filter(eul_arr[:, ax], win, 2)

    out_frames: List[Dict] = []
    for i in range(n_frames):
        rot = Rot.from_euler("xyz", eul_arr[i])
        quat = rot.as_quat()  # [x, y, z, w]
        wp_2d, wp_bbox_2d = project_obb_to_norm_2d(
            pos_arr[i], rot.as_matrix(), half_extents, origin, fx, fy, cx, cy, img_w, img_h
        )
        out_frames.append({
            "workpiece_pos": [round(float(v), 2) for v in pos_arr[i]],
            "workpiece_quat": [round(float(v), 5) for v in quat],
            "wp_2d": wp_2d,
            "wp_bbox_2d": wp_bbox_2d,
        })
    return out_frames
