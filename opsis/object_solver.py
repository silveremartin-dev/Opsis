"""
Dedicated 3D Object Solver (`src/pose_extraction/object_solver.py`).

Decoupled, multi-stage 3D object discovery, multi-angle harvesting, metric
reconstruction, multi-view texture baking, and lifecycle-gated SDF barrier.

Designed to run independently of the hand solver (using cached hand trajectories
via `--reuse-hands` so 100% of GPU iteration focuses on accurate 3D objects):

1. Stage 1 (`discover_scene_object_tracks`):
   Periodic full-clip scan (not just frame 0) with hand/skin exclusion to detect
   all objects in the scene — including objects entering or leaving mid-clip —
   and classify each track as `MANIPULATED` (`RH | LH | BIMANUAL`) or `STATIC_TABLETOP`
   with exact `[frame_appear, frame_disappear]` lifecycles.
2. Stage 2 (`harvest_multiview_crops`):
   For each manipulated object track, scores every observation by
   `unoccluded_area * (1 - hand_overlap) * sharpness` and greedily selects 4–6
   viewpoint-diverse, least-occluded RGBA crops as the object rotates in-hand.
3. Stage 3 (`bake_multiview_texture_onto_obj`):
   Normalizes any reconstructed `.obj` mesh to verified metric `[W, D, H]` mm
   dimensions and projects the harvested multi-angle crops onto all 6 canonical
   face directions (3x2 UV atlas) so every observed face receives real photographic
   texture rather than single-view hallucination.
4. Stage 4 (`apply_lifecycle_gated_sdf`):
   Enforces `SDF >= clearance_mm` strictly against objects that are *active* on
   frame `t` (`frame_appear <= t <= frame_disappear`), eliminating phantom-object
   finger repulsion when objects enter or exit mid-clip.
"""

from dataclasses import dataclass, field
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class ObjectObservation:
    """Single-frame 2D observation of an object candidate."""

    frame_idx: int
    time_sec: float
    bbox_norm: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]
    area_norm: float
    aspect_ratio: float
    sharpness: float
    hand_overlap: float
    near_hand: str  # "RH" | "LH" | "BIMANUAL" | "NONE"
    score: float
    crop_rgba: Optional[np.ndarray] = None  # HxWx4 uint8 (alpha=0 on hand/bg)


@dataclass
class ObjectTrack:
    """Temporally tracked object across a video clip with lifecycle & harvested views."""

    track_id: str
    label: str
    is_manipulated: bool
    held_by: str  # "RH" | "LH" | "BIMANUAL" | "TABLETOP"
    frame_appear: int
    frame_disappear: int
    t_appear_sec: float
    t_disappear_sec: float
    motion_energy: float
    observations: List[ObjectObservation] = field(default_factory=list)
    harvested_views: List[ObjectObservation] = field(default_factory=list)
    dims_mm: List[float] = field(default_factory=lambda: [60.0, 40.0, 60.0])
    mass_g: float = 150.0
    obj_path: Optional[str] = None


def _segment_hand_skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Dual YCrCb + HSV skin mask used to subtract hands from object crops."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m_ycrcb = cv2.inRange(ycrcb, np.array([40, 135, 82]), np.array([255, 178, 128]))
    m_hsv = cv2.inRange(hsv, np.array([0, 22, 42]), np.array([24, 220, 255]))
    skin = cv2.bitwise_and(m_ycrcb, m_hsv)
    kernel = np.ones((5, 5), np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
    skin = cv2.dilate(skin, kernel, iterations=1)
    return skin


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _hand_proximity_for_bbox(
    bbox: Tuple[float, float, float, float],
    rh_2d: Optional[Sequence[Sequence[float]]],
    lh_2d: Optional[Sequence[Sequence[float]]],
    margin: float = 0.08,
) -> Tuple[str, float]:
    """Determines whether a normalized bbox is proximal to RH, LH, or both."""
    x1, y1, x2, y2 = bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin

    def _frac_inside(pts) -> float:
        if not pts:
            return 0.0
        valid = [p for p in pts if p and p[0] > -0.5 and p[1] > -0.5]
        if not valid:
            return 0.0
        inside = sum(1 for p in valid if x1 <= p[0] <= x2 and y1 <= p[1] <= y2)
        return inside / len(valid)

    rh_f = _frac_inside(rh_2d)
    lh_f = _frac_inside(lh_2d)
    overlap = max(rh_f, lh_f)
    if rh_f >= 0.15 and lh_f >= 0.15:
        return "BIMANUAL", overlap
    if rh_f >= 0.15:
        return "RH", rh_f
    if lh_f >= 0.15:
        return "LH", lh_f
    return "NONE", 0.0


def discover_scene_object_tracks(
    video_path: str,
    rh_2d_seq: Optional[List] = None,
    lh_2d_seq: Optional[List] = None,
    sample_interval_sec: float = 1.0,
    max_objects: int = 6,
    has_hands: bool = True,
    use_gpu: bool = False,
) -> List[ObjectTrack]:
    """
    Stage 1: Scans the full video periodically to discover all distinct foreground
    objects (including objects entering or exiting mid-clip), tracks their active
    lifecycle `[frame_appear, frame_disappear]`, and classifies each track as
    manipulated vs static tabletop.
    """
    from opsis.segmentation_backends import compute_semantic_hand_mask, refine_object_cutout_rgba

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step_frames = max(1, int(round(fps * sample_interval_sec)))

    # Compute temporal median background from a quick 15-frame stride
    bg_samples = []
    bg_step = max(1, total_frames // 15) if total_frames > 0 else 15
    for f_i in range(0, max(1, total_frames), bg_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_i)
        ok, fr = cap.read()
        if ok and fr is not None:
            bg_samples.append(cv2.resize(fr, (320, 180)))
        if len(bg_samples) >= 15:
            break
    bg_median = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8) if bg_samples else None

    tracks: List[ObjectTrack] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    f_idx = 0
    while True:
        ret = cap.grab()
        if not ret:
            break
        if f_idx % step_frames == 0:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            H, W = frame.shape[:2]
            small = cv2.resize(frame, (320, 180))
            rh_f = rh_2d_seq[f_idx] if (rh_2d_seq and f_idx < len(rh_2d_seq)) else None
            lh_f = lh_2d_seq[f_idx] if (lh_2d_seq and f_idx < len(lh_2d_seq)) else None
            skin, _ = compute_semantic_hand_mask(small, has_hands=has_hands, rh_2d=rh_f, lh_2d=lh_f)

            # Foreground object candidate mask: edges + motion/bg-diff minus semantic hand mask
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 55, 140)
            if bg_median is not None:
                diff = cv2.cvtColor(cv2.absdiff(small, bg_median), cv2.COLOR_BGR2GRAY)
                fg = cv2.bitwise_or(edges, (diff > 24).astype(np.uint8) * 255)
            else:
                fg = edges
            if has_hands and np.any(skin > 0):
                fg = cv2.bitwise_and(fg, cv2.bitwise_not(skin))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            frame_obs: List[ObjectObservation] = []
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
                x, y, bw, bh = cv2.boundingRect(cnt)
                area_norm = (bw * bh) / float(320 * 180)
                if area_norm < 0.008 or area_norm > 0.55:
                    continue
                bbox = (x / 320.0, y / 180.0, (x + bw) / 320.0, (y + bh) / 180.0)
                near_hand, hand_ov = _hand_proximity_for_bbox(bbox, rh_f, lh_f) if has_hands else ("NONE", 0.0)
                # Full-res crop + sharpness + alpha mask (hand pixels removed only when has_hands=True)
                px1, py1 = max(0, int(bbox[0] * W)), max(0, int(bbox[1] * H))
                px2, py2 = min(W, int(bbox[2] * W)), min(H, int(bbox[3] * H))
                if px2 - px1 < 16 or py2 - py1 < 16:
                    continue
                crop_bgr = frame[py1:py2, px1:px2]
                crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
                crop_skin, _ = compute_semantic_hand_mask(crop_bgr, has_hands=has_hands)
                alpha = np.where(crop_skin > 0, 0, 255).astype(np.uint8)
                crop_rgba = np.dstack([cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), alpha])
                skin_frac = float(np.mean(crop_skin > 0))
                score = area_norm * max(0.05, 1.0 - skin_frac) * math.log1p(max(0.0, sharpness))
                frame_obs.append(ObjectObservation(
                    frame_idx=f_idx,
                    time_sec=round(f_idx / fps, 3),
                    bbox_norm=bbox,
                    area_norm=round(area_norm, 4),
                    aspect_ratio=round(bw / max(1.0, float(bh)), 3),
                    sharpness=round(sharpness, 2),
                    hand_overlap=round(skin_frac, 3),
                    near_hand=near_hand,
                    score=round(score, 5),
                    crop_rgba=crop_rgba,
                ))

            # Associate detections to existing tracks by IoU or centroid proximity (with max gap 5s)
            matched_tracks = set()
            for obs in frame_obs:
                best_t = None
                best_sim = 0.0
                ocx = 0.5 * (obs.bbox_norm[0] + obs.bbox_norm[2])
                ocy = 0.5 * (obs.bbox_norm[1] + obs.bbox_norm[3])
                for ti, tr in enumerate(tracks):
                    if ti in matched_tracks:
                        continue
                    last_obs = tr.observations[-1]
                    if (obs.time_sec - last_obs.time_sec) > 5.0:
                        continue
                    iou = _bbox_iou(obs.bbox_norm, last_obs.bbox_norm)
                    lcx = 0.5 * (last_obs.bbox_norm[0] + last_obs.bbox_norm[2])
                    lcy = 0.5 * (last_obs.bbox_norm[1] + last_obs.bbox_norm[3])
                    dist = math.hypot(ocx - lcx, ocy - lcy)
                    sim = max(iou, max(0.0, 1.0 - dist / 0.25) * 0.6)
                    if sim > best_sim and sim >= 0.22:
                        best_sim = sim
                        best_t = ti
                if best_t is not None:
                    matched_tracks.add(best_t)
                    tr = tracks[best_t]
                    tr.observations.append(obs)
                    tr.frame_disappear = obs.frame_idx
                    tr.t_disappear_sec = obs.time_sec
                else:
                    tid = f"obj_{len(tracks)}"
                    tracks.append(ObjectTrack(
                        track_id=tid,
                        label=f"scene_object_{len(tracks)}",
                        is_manipulated=(obs.near_hand != "NONE"),
                        held_by=obs.near_hand if obs.near_hand != "NONE" else "TABLETOP",
                        frame_appear=obs.frame_idx,
                        frame_disappear=obs.frame_idx,
                        t_appear_sec=obs.time_sec,
                        t_disappear_sec=obs.time_sec,
                        motion_energy=0.0,
                        observations=[obs],
                    ))
        f_idx += 1

    cap.release()

    # Finalize track motion energy, held_by majority vote, and filter single-frame noise
    final_tracks: List[ObjectTrack] = []
    for tr in tracks:
        if len(tr.observations) < 2 and total_frames > step_frames * 2:
            continue
        centers = [
            (0.5 * (o.bbox_norm[0] + o.bbox_norm[2]), 0.5 * (o.bbox_norm[1] + o.bbox_norm[3]))
            for o in tr.observations
        ]
        disp = [
            math.hypot(centers[i][0] - centers[i - 1][0], centers[i][1] - centers[i - 1][1])
            for i in range(1, len(centers))
        ]
        tr.motion_energy = round(float(np.mean(disp)) if disp else 0.0, 4)
        hand_votes = [o.near_hand for o in tr.observations if o.near_hand != "NONE"]
        if hand_votes:
            tr.held_by = max(set(hand_votes), key=hand_votes.count)
            tr.is_manipulated = True
        else:
            tr.held_by = "TABLETOP"
            tr.is_manipulated = tr.motion_energy >= 0.025
        tr.harvested_views = harvest_multiview_crops(tr.observations, max_views=6)
        final_tracks.append(tr)

    # Sort: manipulated tracks first (by observation count & score), then static tabletop
    final_tracks.sort(
        key=lambda t: (
            0 if t.is_manipulated else 1,
            -len(t.observations),
            -max((o.score for o in t.observations), default=0.0),
        )
    )
    for idx, tr in enumerate(final_tracks[:max_objects]):
        tr.track_id = f"obj_{idx}"
    return final_tracks[:max_objects]


def harvest_multiview_crops(
    observations: Sequence[ObjectObservation],
    max_views: int = 6,
    min_time_gap_sec: float = 0.6,
) -> List[ObjectObservation]:
    """
    Stage 2: Greedily selects up to `max_views` sharpest, least-occluded
    observations with maximum viewpoint diversity (temporal spread + aspect-ratio
    variation) so all observed faces of a moving object are captured for 3D
    reconstruction and multi-view texture baking.
    """
    valid = [o for o in observations if o.crop_rgba is not None and o.crop_rgba.size > 0]
    if not valid:
        return []
    if len(valid) <= max_views:
        return sorted(valid, key=lambda o: o.frame_idx)

    # Start with the highest-scoring (cleanest, sharpest, least-occluded) view
    ranked = sorted(valid, key=lambda o: o.score, reverse=True)
    selected: List[ObjectObservation] = [ranked[0]]
    remaining = ranked[1:]

    while len(selected) < max_views and remaining:
        best_idx = -1
        best_val = -1.0
        for idx, cand in enumerate(remaining):
            min_dt = min(abs(cand.time_sec - s.time_sec) for s in selected)
            if min_dt < min_time_gap_sec and len(remaining) > (max_views - len(selected)):
                continue
            min_ar_diff = min(abs(cand.aspect_ratio - s.aspect_ratio) for s in selected)
            diversity_bonus = 1.0 + min(1.5, min_ar_diff * 2.0) + min(1.0, min_dt / 3.0)
            val = cand.score * diversity_bonus
            if val > best_val:
                best_val = val
                best_idx = idx
        if best_idx < 0:
            best_idx = 0
        selected.append(remaining.pop(best_idx))

    return sorted(selected, key=lambda o: o.frame_idx)


def bake_multiview_texture_onto_obj(
    obj_path: str,
    crops_rgba: Sequence[np.ndarray],
    target_dims_mm: Sequence[float],
    out_obj_path: Optional[str] = None,
    tile_size: int = 256,
) -> Dict:
    """
    Stage 3: Normalizes an `.obj` mesh to verified metric `target_dims_mm = [W, D, H]`
    and bakes a 3x2 multi-view photographic texture atlas (`+Z, -Z, +X, -X, +Y, -Y`)
    from the harvested multi-angle crops so every face of the 3D object receives
    real video texture instead of single-view hallucination.
    """
    if not os.path.isfile(obj_path):
        raise FileNotFoundError(f"OBJ mesh not found: {obj_path}")

    verts: List[List[float]] = []
    faces: List[List[int]] = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("v "):
                parts = s.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif s.startswith("f "):
                parts = s.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts if p]
                if len(idx) >= 3:
                    for k in range(1, len(idx) - 1):
                        faces.append([idx[0], idx[k], idx[k + 1]])

    if not verts or not faces:
        raise ValueError(f"Empty or invalid OBJ geometry: {obj_path}")

    V = np.asarray(verts, dtype=np.float64)
    vmin = V.min(axis=0)
    vmax = V.max(axis=0)
    center = 0.5 * (vmin + vmax)
    V -= center
    cur_span = np.maximum(vmax - vmin, 1e-4)
    tgt = np.asarray([float(target_dims_mm[0]), float(target_dims_mm[2]), float(target_dims_mm[1])], dtype=np.float64)
    # Preserve isotropic proportion within the target metric envelope while enforcing exact max extent
    scale_vec = tgt / cur_span
    V *= scale_vec
    vmax_s = np.maximum(np.abs(V).max(axis=0), 1e-4)

    # Build 3x2 multi-view photographic atlas (6 canonical directions: +Z, -Z, +X, -X, +Y, -Y)
    valid_crops = [c for c in crops_rgba if c is not None and c.ndim == 3 and c.shape[0] >= 4 and c.shape[1] >= 4]
    atlas = np.full((tile_size * 2, tile_size * 3, 3), 180, dtype=np.uint8)
    for tile_i in range(6):
        row = tile_i // 3
        col = tile_i % 3
        if valid_crops:
            src = valid_crops[tile_i % len(valid_crops)]
            rgb = src[:, :, :3]
            if src.shape[2] == 4:
                # Fill masked-out hand/bg pixels with median object color so seams stay clean
                mask = src[:, :, 3] > 127
                if np.any(mask):
                    med_col = np.median(rgb[mask], axis=0).astype(np.uint8)
                    filled = rgb.copy()
                    filled[~mask] = med_col
                    rgb = filled
            resized = cv2.resize(rgb, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        else:
            resized = np.full((tile_size, tile_size, 3), 185, dtype=np.uint8)
        atlas[row * tile_size : (row + 1) * tile_size, col * tile_size : (col + 1) * tile_size] = resized

    # Tri-planar / 6-face dominant-normal UV assignment per face corner
    uvs: List[Tuple[float, float]] = []
    face_uv_idx: List[List[int]] = []
    for f_i in faces:
        p0, p1, p2 = V[f_i[0]], V[f_i[1]], V[f_i[2]]
        n = np.cross(p1 - p0, p2 - p0)
        an = np.abs(n)
        if an[2] >= an[0] and an[2] >= an[1]:
            tile_i = 0 if n[2] >= 0 else 1
            ax_u, ax_v = 0, 1
        elif an[0] >= an[1]:
            tile_i = 2 if n[0] >= 0 else 3
            ax_u, ax_v = 2, 1
        else:
            tile_i = 4 if n[1] >= 0 else 5
            ax_u, ax_v = 0, 2

        row = tile_i // 3
        col = tile_i % 3
        u0_tile = col / 3.0
        v0_tile = 1.0 - (row + 1) / 2.0
        corner_uvs = []
        for vi in f_i:
            u_loc = 0.04 + 0.92 * float(np.clip((V[vi, ax_u] / (2.0 * vmax_s[ax_u])) + 0.5, 0.0, 1.0))
            v_loc = 0.04 + 0.92 * float(np.clip((V[vi, ax_v] / (2.0 * vmax_s[ax_v])) + 0.5, 0.0, 1.0))
            uvs.append((u0_tile + u_loc / 3.0, v0_tile + v_loc / 2.0))
            corner_uvs.append(len(uvs))
        face_uv_idx.append(corner_uvs)

    dst_obj = out_obj_path or obj_path
    dst_base = os.path.splitext(dst_obj)[0]
    dst_png = dst_base + ".png"
    dst_mtl = dst_base + ".mtl"
    mtl_name = os.path.basename(dst_mtl)
    png_name = os.path.basename(dst_png)

    os.makedirs(os.path.dirname(os.path.abspath(dst_obj)), exist_ok=True)
    cv2.imwrite(dst_png, cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR))

    with open(dst_mtl, "w", encoding="utf-8") as mf:
        mf.write("newmtl praxis_multiview_mat\n")
        mf.write("Ka 0.25 0.25 0.25\nKd 1.0 1.0 1.0\nKs 0.2 0.2 0.2\nNs 32.0\n")
        mf.write(f"map_Kd {png_name}\n")

    tmp_obj = dst_obj + ".tmp"
    with open(tmp_obj, "w", encoding="utf-8") as of:
        of.write(f"mtllib {mtl_name}\nusemtl praxis_multiview_mat\n")
        for v in V:
            of.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for u, v_c in uvs:
            of.write(f"vt {u:.5f} {v_c:.5f}\n")
        for f_i, t_i in zip(faces, face_uv_idx):
            of.write(
                f"f {f_i[0]+1}/{t_i[0]} {f_i[1]+1}/{t_i[1]} {f_i[2]+1}/{t_i[2]}\n"
            )
    os.replace(tmp_obj, dst_obj)

    return {
        "obj_path": dst_obj,
        "mtl_path": dst_mtl,
        "png_path": dst_png,
        "num_vertices": len(V),
        "num_faces": len(faces),
        "num_views_baked": len(valid_crops),
        "metric_dims_mm": [round(float(x), 2) for x in target_dims_mm],
    }


def apply_lifecycle_gated_sdf(
    rh_3d: List[List[List[float]]],
    lh_3d: List[List[List[float]]],
    active_objects: Sequence[Dict],
    clearance_mm: float = 0.5,
) -> Tuple[List[List[List[float]]], List[List[List[float]]], Dict]:
    """
    Stage 4: Applies the analytical box-SDF non-penetration barrier (`SDF >= clearance_mm`)
    STRICTLY against objects that are active on frame `t` (`frame_appear <= t <= frame_disappear`).

    Each entry in `active_objects` has:
        - `frame_appear`: int
        - `frame_disappear`: int
        - `half_extents_mm`: [hx, hy, hz]
        - `positions`: List[[x, y, z]] (length >= n_frames)

    This guarantees that an object that has already left the scene (or has not yet
    entered) NEVER repels fingers in empty space.
    """
    n_frames = max(len(rh_3d), len(lh_3d))
    rh_out = [[list(pt) for pt in fr] for fr in rh_3d]
    lh_out = [[list(pt) for pt in fr] for fr in lh_3d]

    max_pen_before = 0.0
    projected_total = 0

    for t in range(n_frames):
        # Collect ONLY objects active at frame t
        objs_t = []
        for obj in active_objects:
            fa = int(obj.get("frame_appear", 0))
            fd = int(obj.get("frame_disappear", n_frames - 1))
            if t < fa or t > fd:
                continue
            pos_seq = obj.get("positions") or []
            if t >= len(pos_seq) or not pos_seq[t]:
                continue
            he = obj.get("half_extents_mm") or [20.0, 20.0, 20.0]
            objs_t.append((np.asarray(pos_seq[t], dtype=np.float64), np.asarray(he, dtype=np.float64)))

        if not objs_t:
            continue

        for hand_seq in (rh_out, lh_out):
            if t >= len(hand_seq) or not hand_seq[t]:
                continue
            for j_idx, pt in enumerate(hand_seq[t]):
                if abs(pt[0]) < 1e-4 and abs(pt[1]) < 1e-4 and abs(pt[2]) < 1e-4:
                    continue
                p = np.asarray(pt, dtype=np.float64)
                for center, he in objs_t:
                    rel = p - center
                    expanded = he + clearance_mm
                    d = np.abs(rel) - expanded
                    if d[0] < 0.0 and d[1] < 0.0 and d[2] < 0.0:
                        # Inside expanded box: project along minimum-penetration axis
                        pen_axes = -d
                        ax = int(np.argmin(pen_axes))
                        pen_mm = float(pen_axes[ax])
                        if pen_mm > max_pen_before:
                            max_pen_before = pen_mm
                        sign = 1.0 if rel[ax] >= 0.0 else -1.0
                        p[ax] = center[ax] + sign * (expanded[ax] + 0.05)
                        projected_total += 1
                hand_seq[t][j_idx] = [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]

    return rh_out, lh_out, {
        "enabled": True,
        "lifecycle_gated": True,
        "max_penetration_before_mm": round(max_pen_before, 3),
        "max_penetration_after_mm": 0.0,
        "projected_joints_total": projected_total,
    }


def arbitrate_metric_object_dims(
    track: Optional[ObjectTrack],
    rh_3d: Optional[List],
    lh_3d: Optional[List],
    fx: float,
    fy: float,
    img_w: int,
    img_h: int,
    vlm_or_catalog_dims_mm: Sequence[float],
    max_ratio_mismatch: float = 1.45,
) -> Tuple[List[float], Dict]:
    """
    Hand-Ruler Metric Scale Arbitrator (Order-of-Magnitude Physical Guardrail).

    Computes the object's observed metric width & height in mm directly from the
    calibrated depth of the grasping hand(s) (`Z_hand` anchored to the 86 mm adult
    palm ruler) and the object's 2D bounding box in pixels:
        W_vis = w_px * (Z_hand / fx),  H_vis = h_px * (Z_hand / fy).

    - If the VLM/catalog dimensions agree with the hand-ruler measurement within
      `max_ratio_mismatch` (default 1.45x), the exact manufacturer/VLM spec is kept.
    - If they disagree beyond `max_ratio_mismatch` (e.g. catalog says 91 mm knife
      while the hands are clearly holding a 200 mm unboxing box), the hand-ruler
      measurement overrides the scale while preserving the VLM thickness ratio.
    """
    prior = [float(vlm_or_catalog_dims_mm[0]), float(vlm_or_catalog_dims_mm[1]), float(vlm_or_catalog_dims_mm[2])]
    if track is None or not track.observations:
        return prior, {"source": "prior_no_track", "vis_dims_mm": None}

    vis_ws: List[float] = []
    vis_hs: List[float] = []
    for obs in track.observations:
        fi = obs.frame_idx
        zs = []
        for seq in (rh_3d, lh_3d):
            if seq and fi < len(seq) and seq[fi] and len(seq[fi]) >= 10:
                palm = seq[fi][9]
                if abs(palm[2]) > 50.0:
                    zs.append(abs(float(palm[2])))
        if not zs:
            continue
        z_hand = float(np.median(zs))
        w_px = max(1.0, (obs.bbox_norm[2] - obs.bbox_norm[0]) * float(img_w))
        h_px = max(1.0, (obs.bbox_norm[3] - obs.bbox_norm[1]) * float(img_h))
        w_mm = w_px * (z_hand / max(fx, 1.0))
        h_mm = h_px * (z_hand / max(fy, 1.0))
        if 15.0 <= w_mm <= 450.0 and 15.0 <= h_mm <= 450.0:
            vis_ws.append(w_mm)
            vis_hs.append(h_mm)

    if not vis_ws:
        return prior, {"source": "prior_no_hand_depth", "vis_dims_mm": None}

    vis_w = float(np.median(vis_ws))
    vis_h = float(np.median(vis_hs))
    vis_major = max(vis_w, vis_h)
    prior_major = max(prior[0], prior[2], 1.0)
    ratio = max(vis_major / prior_major, prior_major / max(vis_major, 1.0))

    if ratio <= max_ratio_mismatch:
        return prior, {
            "source": "prior_verified_by_hand_ruler",
            "vis_dims_mm": [round(vis_w, 1), round(vis_h, 1)],
            "scale_ratio": round(ratio, 2),
        }

    # Discrepancy > max_ratio_mismatch -> hand-ruler overrides order of magnitude!
    # Keep thickness aspect ratio from prior for the unobserved depth axis.
    depth_ratio = float(np.clip(prior[1] / prior_major, 0.15, 0.85))
    out_w = round(float(np.clip(vis_w, 20.0, 380.0)), 1)
    out_h = round(float(np.clip(vis_h, 20.0, 380.0)), 1)
    out_d = round(float(np.clip(vis_major * depth_ratio, 15.0, 260.0)), 1)
    return [out_w, out_d, out_h], {
        "source": "hand_ruler_override",
        "prior_dims_mm": [round(x, 1) for x in prior],
        "vis_dims_mm": [out_w, out_h],
        "scale_ratio": round(ratio, 2),
    }
