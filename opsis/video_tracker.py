"""
Continuous Frame-by-Frame Object Tracker (`opsis/video_tracker.py`).

Propagates initial Gemini Vision `box_2d` detections continuously across ALL
frames of a 0-cut video shot (both forward and backward from each object's seed
keyframe):
  1. GPU Primary (`sam2_video_propagator`): Loads `SAM("sam2.1_b.pt")` ONCE for
     an entire batch of clips, propagates pixel-exact object masks across the
     video (excluding semantic hand pixels when `has_hands=True`), harvests
     sharp, viewpoint-diverse RGBA cutouts, and immediately unloads SAM-2.
  2. Fast Optical-Flow Tracker (`lk_optical_flow`): Tracks rigid object corners
     forward & backward with `cv2.calcOpticalFlowPyrLK` to estimate per-frame
     moving bounding boxes, visibility lifecycles, and 2D/3D rotation deltas
     even on CPU or between SAM-2 stride keyframes.

Every tracked object receives dense per-frame `frame_bboxes_norm[f]`,
`frame_angles_deg[f]`, accurate `[frame_appear, frame_disappear]`, and clean
multi-angle RGBA cutouts for 3D reconstruction & 6-face baking.
"""

from typing import Dict, List, Optional, Tuple
import gc
import math

import cv2
import numpy as np

from opsis.object_solver import ObjectObservation, ObjectTrack
from opsis.segmentation_backends import compute_semantic_hand_mask


def _interpolate_dense_bboxes(
    sparse_boxes: Dict[int, Tuple[float, float, float, float]],
    n_frames: int,
) -> Dict[int, Tuple[float, float, float, float]]:
    """Linearly interpolates sparse keyframe bboxes to dense frame-by-frame coverage within [min_f, max_f]."""
    if not sparse_boxes:
        return {}
    keys = sorted(sparse_boxes.keys())
    if len(keys) == 1:
        k0 = keys[0]
        return {k0: sparse_boxes[k0]}
    dense: Dict[int, Tuple[float, float, float, float]] = {}
    for idx_k in range(len(keys) - 1):
        f0, f1 = keys[idx_k], keys[idx_k + 1]
        b0, b1 = sparse_boxes[f0], sparse_boxes[f1]
        span = max(1, f1 - f0)
        for f in range(f0, f1 + 1):
            a = (f - f0) / float(span)
            dense[f] = (
                round((1.0 - a) * b0[0] + a * b1[0], 5),
                round((1.0 - a) * b0[1] + a * b1[1], 5),
                round((1.0 - a) * b0[2] + a * b1[2], 5),
                round((1.0 - a) * b0[3] + a * b1[3], 5),
            )
    return dense


def _interpolate_dense_angles(
    sparse_angles: Dict[int, float],
) -> Dict[int, float]:
    """Linearly interpolates sparse rotation estimates (degrees) across [min_f, max_f]."""
    if not sparse_angles:
        return {}
    keys = sorted(sparse_angles.keys())
    if len(keys) == 1:
        return {keys[0]: sparse_angles[keys[0]]}
    dense: Dict[int, float] = {}
    for idx_k in range(len(keys) - 1):
        f0, f1 = keys[idx_k], keys[idx_k + 1]
        a0, a1 = sparse_angles[f0], sparse_angles[f1]
        span = max(1, f1 - f0)
        for f in range(f0, f1 + 1):
            t = (f - f0) / float(span)
            dense[f] = round((1.0 - t) * a0 + t * a1, 2)
    return dense


def _estimate_affine_step_lk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    bbox_px: Tuple[float, float, float, float],
    w: int,
    h: int,
) -> Tuple[Tuple[float, float, float, float], float, bool]:
    """
    Tracks rigid corners inside `bbox_px` from `prev_gray` to `curr_gray` via
    Lucas-Kanade optical flow and estimates updated `(x0, y0, x1, y1)` + in-plane
    rotation delta (degrees).
    """
    x0, y0, x1, y1 = bbox_px
    ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
    ix1, iy1 = min(w, int(round(x1))), min(h, int(round(y1)))
    if (ix1 - ix0) < 16 or (iy1 - iy0) < 16:
        return bbox_px, 0.0, False

    roi = prev_gray[iy0:iy1, ix0:ix1]
    pts = cv2.goodFeaturesToTrack(roi, maxCorners=48, qualityLevel=0.04, minDistance=5, blockSize=5)
    if pts is None or len(pts) < 5:
        return bbox_px, 0.0, False
    pts[:, 0, 0] += ix0
    pts[:, 0, 1] += iy0

    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts, None,
        winSize=(19, 19), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
    )
    if nxt is None or st is None:
        return bbox_px, 0.0, False
    good_prev = pts[st.ravel() == 1].reshape(-1, 2)
    good_curr = nxt[st.ravel() == 1].reshape(-1, 2)
    if len(good_prev) < 4:
        return bbox_px, 0.0, False

    # Robust median displacement + optional affine scale/rotation
    deltas = good_curr - good_prev
    dx = float(np.median(deltas[:, 0]))
    dy = float(np.median(deltas[:, 1]))
    d_angle = 0.0
    scale_s = 1.0
    if len(good_prev) >= 6:
        try:
            M, inliers = cv2.estimateAffinePartial2D(good_prev, good_curr, method=cv2.RANSAC, ransacReprojThreshold=4.0)
            if M is not None and inliers is not None and int(np.sum(inliers)) >= 4:
                s_est = math.hypot(float(M[0, 0]), float(M[0, 1]))
                if 0.88 <= s_est <= 1.12:
                    scale_s = s_est
                    d_angle = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
                    d_angle = float(np.clip(d_angle, -18.0, 18.0))
        except Exception:
            pass

    cx = 0.5 * (x0 + x1) + dx
    cy = 0.5 * (y0 + y1) + dy
    bw = float(np.clip((x1 - x0) * scale_s, 20.0, w * 0.96))
    bh = float(np.clip((y1 - y0) * scale_s, 20.0, h * 0.96))
    nx0 = float(np.clip(cx - 0.5 * bw, 0.0, w - 20.0))
    ny0 = float(np.clip(cy - 0.5 * bh, 0.0, h - 20.0))
    nx1 = float(np.clip(nx0 + bw, nx0 + 20.0, float(w)))
    ny1 = float(np.clip(ny0 + bh, ny0 + 20.0, float(h)))
    return (nx0, ny0, nx1, ny1), d_angle, True


def track_batch_continuously(
    states: List[Dict],
    has_hands: bool = True,
    use_gpu: bool = False,
    sam_stride_sec: float = 0.5,
    flow_stride_frames: int = 3,
    max_harvested_views: int = 6,
) -> str:
    """
    Continuous frame-by-frame object tracking across ALL clips in `states`:
      - Loads `SAM("sam2.1_b.pt")` ONCE on GPU (when `use_gpu=True`), propagates
        each discovered object's mask forward & backward across the entire clip
        at `sam_stride_sec` (snapping every bounding box to the true object mask
        and stripping hand pixels), harvests up to 6 diverse sharp RGBA cutouts,
        and immediately unloads SAM-2.
      - Fills in continuous intermediate frames via Lucas-Kanade optical flow +
        linear interpolation so EVERY frame `0..n_frames-1` has a real moving
        `bbox_2d` and cumulative rotation estimate `frame_angles_deg`.
    """
    sam_model = None
    backend = "lk_optical_flow"
    if use_gpu:
        try:
            import torch
            from ultralytics import SAM
            if torch.cuda.is_available():
                print("  [SAM-2 Video] Loading sam2.1_b.pt ONCE for continuous multi-frame tracking...", flush=True)
                sam_model = SAM("sam2.1_b.pt")
                backend = "sam2.1_b_video_propagator"
        except Exception as e:
            print(f"  [!] SAM-2 Video unavailable ({e}), using continuous LK optical-flow tracker.", flush=True)
            sam_model = None

    total_tracked_frames = 0
    total_cutouts = 0

    for st in states:
        mp4 = st["mp4"]
        tracks: List[ObjectTrack] = st.get("tracks") or []
        if not tracks:
            continue

        cap = cv2.VideoCapture(mp4)
        if not cap.isOpened():
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or st.get("w", 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or st.get("h", 720)
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or st.get("fps", 30.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or st.get("n_frames", 1)

        # Read strided frames ONCE per clip into memory (resized gray for fast LK + RGB on SAM keyframes)
        step = max(1, int(flow_stride_frames))
        if n_frames > 1200:
            step = max(step, n_frames // 400)
        sam_step = max(step, int(round(fps * sam_stride_sec)))

        sampled_indices = sorted(set(list(range(0, n_frames, step)) + [n_frames - 1]))
        # Ensure every track's seed frame is included
        for tr in tracks[:5]:
            bf = int(np.clip(getattr(tr, "best_frame_idx", tr.frame_appear), 0, n_frames - 1))
            if bf not in sampled_indices:
                sampled_indices.append(bf)
        sampled_indices = sorted(set(sampled_indices))

        gray_cache: Dict[int, np.ndarray] = {}
        bgr_sam_cache: Dict[int, np.ndarray] = {}
        sam_frame_set = set(range(0, n_frames, sam_step)) | {
            int(np.clip(getattr(tr, "best_frame_idx", tr.frame_appear), 0, n_frames - 1))
            for tr in tracks[:5]
        }

        cur_pos = 0
        wanted_set = set(sampled_indices)
        while cur_pos < n_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if cur_pos in wanted_set:
                gray_cache[cur_pos] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if cur_pos in sam_frame_set:
                    bgr_sam_cache[cur_pos] = frame
            cur_pos += 1
        cap.release()

        if not gray_cache:
            continue
        avail_frames = sorted(gray_cache.keys())

        for tr in tracks[:8]:
            seed_bb = getattr(tr, "best_bbox", None)
            if not seed_bb or len(seed_bb) != 4:
                continue
            # Fast, cut-safe path when Gemini 1-FPS already provided dense per-second confirmed detections!
            confirmed_map = getattr(tr, "confirmed_bboxes_by_frame", None) or {}
            intervals = getattr(tr, "intervals", None) or []
            if confirmed_map and intervals:
                dense_norm: Dict[int, Tuple[float, float, float, float]] = {}
                dense_angles: Dict[int, float] = {}
                sorted_cf = sorted(confirmed_map.keys())
                for iv in intervals:
                    f_in = max(0, int(iv.get("frame_in", 0)))
                    f_out = min(n_frames - 1, int(iv.get("frame_out", n_frames - 1)))
                    seg_keys = [f for f in sorted_cf if f_in <= f <= f_out]
                    if not seg_keys:
                        continue
                    seg_sparse: Dict[int, Tuple[float, float, float, float]] = {}
                    for fk in seg_keys:
                        b = confirmed_map[fk]
                        seg_sparse[fk] = (
                            max(0.0, float(b[0]) / float(w)),
                            max(0.0, float(b[1]) / float(h)),
                            min(1.0, float(b[2]) / float(w)),
                            min(1.0, float(b[3]) / float(h)),
                        )
                    # Hold boundary boxes gently to [f_in, first] and [last, f_out] within this interval only
                    seg_sparse.setdefault(f_in, seg_sparse[seg_keys[0]])
                    seg_sparse.setdefault(f_out, seg_sparse[seg_keys[-1]])
                    seg_dense = _interpolate_dense_bboxes(seg_sparse, n_frames)
                    dense_norm.update(seg_dense)
                    # Estimate gentle cumulative rotation across confirmed keyframes via LK optical flow
                    ang_acc = 0.0
                    seg_ang_sparse: Dict[int, float] = {seg_keys[0]: 0.0}
                    for idx_k in range(len(seg_keys) - 1):
                        f0_k, f1_k = seg_keys[idx_k], seg_keys[idx_k + 1]
                        g0 = gray_cache.get(min(avail_frames, key=lambda x: abs(x - f0_k)))
                        g1 = gray_cache.get(min(avail_frames, key=lambda x: abs(x - f1_k)))
                        if g0 is not None and g1 is not None:
                            _, d_ang, ok_lk = _estimate_affine_step_lk(g0, g1, tuple(float(v) for v in confirmed_map[f0_k]), w, h)
                            if ok_lk:
                                ang_acc += d_ang
                        seg_ang_sparse[f1_k] = ang_acc
                    seg_ang_sparse.setdefault(f_in, 0.0)
                    seg_ang_sparse.setdefault(f_out, ang_acc)
                    dense_angles.update(_interpolate_dense_angles(seg_ang_sparse))
                tr.frame_bboxes_norm = dense_norm
                tr.frame_angles_deg = dense_angles
                # CRITICAL: Run SAM-2 pixel-exact foreground segmentation on Gemini-confirmed keyframes
                # so TripoSR / Hunyuan3D / TripoSG receive clean object silhouettes (ZERO background pillow)!
                if sam_model is not None and sorted_cf:
                    pick_kfs = (
                        [sorted_cf[int(round(k * (len(sorted_cf) - 1) / float(max_harvested_views - 1)))] for k in range(max_harvested_views)]
                        if len(sorted_cf) > max_harvested_views else sorted_cf
                    )
                    sam_views: List[ObjectObservation] = []
                    cap_sam = cv2.VideoCapture(mp4)
                    for fk in sorted(set(pick_kfs)):
                        cap_sam.set(cv2.CAP_PROP_POS_FRAMES, int(fk))
                        ok_s, bgr_s = cap_sam.read()
                        if not ok_s or bgr_s is None:
                            continue
                        b = confirmed_map[fk]
                        x0, y0, x1, y1 = [int(round(v)) for v in b]
                        if (x1 - x0) < 16 or (y1 - y0) < 16:
                            continue
                        try:
                            res_s = sam_model.predict(bgr_s, bboxes=[[x0, y0, x1, y1]], verbose=False)
                            if res_s and res_s[0].masks is not None and len(res_s[0].masks.data) > 0:
                                m_arr = res_s[0].masks.data[0].cpu().numpy().astype(np.float32)
                                mask_bin = (cv2.resize(m_arr, (w, h)) > 0.5).astype(np.uint8)
                                if has_hands:
                                    hand_m, _ = compute_semantic_hand_mask(bgr_s, has_hands=True)
                                    mask_bin = np.where(hand_m > 0, 0, mask_bin).astype(np.uint8)
                                ys, xs = np.where(mask_bin > 0)
                                if len(xs) >= 100:
                                    cx0, cx1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 4)
                                    cy0, cy1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 4)
                                    if (cx1 - cx0) * (cy1 - cy0) <= 0.92 * float(w * h):
                                        rgb_c = cv2.cvtColor(bgr_s[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
                                        alpha_c = (mask_bin[cy0:cy1, cx0:cx1] > 0).astype(np.uint8) * 255
                                        rgba_c = np.dstack([rgb_c, alpha_c])
                                        sharp = float(cv2.Laplacian(cv2.cvtColor(rgb_c, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
                                        bb_n = (cx0 / float(w), cy0 / float(h), cx1 / float(w), cy1 / float(h))
                                        sam_views.append(ObjectObservation(
                                            frame_idx=int(fk), time_sec=round(fk / max(fps, 1.0), 3),
                                            bbox_norm=bb_n,
                                            area_norm=round(max(0.001, (bb_n[2] - bb_n[0]) * (bb_n[3] - bb_n[1])), 4),
                                            aspect_ratio=round((cx1 - cx0) / max(1.0, float(cy1 - cy0)), 3),
                                            sharpness=round(sharp, 1), hand_overlap=0.0,
                                            near_hand="RH" if has_hands else "NONE", score=round(sharp, 1),
                                            crop_rgba=rgba_c,
                                        ))
                        except Exception:
                            pass
                    cap_sam.release()
                    if sam_views:
                        tr.harvested_views = sam_views
                        tr.observations = list(sam_views)
                total_tracked_frames += len(dense_norm)
                total_cutouts += len(tr.harvested_views or [])
                continue

            seed_f = int(np.clip(getattr(tr, "best_frame_idx", tr.frame_appear), 0, n_frames - 1))
            # Snap seed_f to closest available frame
            seed_idx_pos = min(range(len(avail_frames)), key=lambda k: abs(avail_frames[k] - seed_f))
            seed_f = avail_frames[seed_idx_pos]

            # Also collect any multi-keyframe Gemini detections on this track as hard re-anchors!
            anchor_boxes_px: Dict[int, Tuple[float, float, float, float]] = {
                seed_f: (float(seed_bb[0]), float(seed_bb[1]), float(seed_bb[2]), float(seed_bb[3]))
            }
            for obs in (tr.observations or []):
                ob_f = min(avail_frames, key=lambda k: abs(k - obs.frame_idx))
                if ob_f not in anchor_boxes_px and obs.bbox_norm:
                    anchor_boxes_px[ob_f] = (
                        obs.bbox_norm[0] * w, obs.bbox_norm[1] * h,
                        obs.bbox_norm[2] * w, obs.bbox_norm[3] * h,
                    )

            sparse_px: Dict[int, Tuple[float, float, float, float]] = {seed_f: anchor_boxes_px[seed_f]}
            sparse_angles: Dict[int, float] = {seed_f: 0.0}
            candidate_cutouts: List[Tuple[float, int, Tuple[float, float, float, float], np.ndarray]] = []

            def _refine_with_sam(f_idx: int, cur_bb: Tuple[float, float, float, float]) -> Tuple[Tuple[float, float, float, float], Optional[np.ndarray]]:
                bgr = bgr_sam_cache.get(f_idx)
                if bgr is None:
                    return cur_bb, None
                x0, y0, x1, y1 = [int(round(v)) for v in cur_bb]
                if (x1 - x0) < 16 or (y1 - y0) < 16:
                    return cur_bb, None
                if sam_model is not None:
                    try:
                        res = sam_model.predict(bgr, bboxes=[[x0, y0, x1, y1]], verbose=False)
                        if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                            m_arr = res[0].masks.data[0].cpu().numpy().astype(np.float32)
                            mask_bin = (cv2.resize(m_arr, (w, h)) > 0.5).astype(np.uint8)
                            if has_hands:
                                hand_m, _ = compute_semantic_hand_mask(bgr, has_hands=True)
                                mask_bin = np.where(hand_m > 0, 0, mask_bin).astype(np.uint8)
                            ys, xs = np.where(mask_bin > 0)
                            if len(xs) >= 100:
                                cx0, cx1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 4)
                                cy0, cy1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 4)
                                # Guard against SAM jumping to the entire background
                                if (cx1 - cx0) * (cy1 - cy0) <= 0.85 * float(w * h):
                                    rgb_c = cv2.cvtColor(bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
                                    alpha_c = (mask_bin[cy0:cy1, cx0:cx1] > 0).astype(np.uint8) * 255
                                    rgba_c = np.dstack([rgb_c, alpha_c])
                                    return (float(cx0), float(cy0), float(cx1), float(cy1)), rgba_c
                    except Exception:
                        pass
                # Lightweight skin-masked cutout when SAM-2 is not active on CPU
                crop_bgr = bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
                if crop_bgr.size > 0 and crop_bgr.shape[0] >= 16 and crop_bgr.shape[1] >= 16:
                    hand_m, _ = compute_semantic_hand_mask(crop_bgr, has_hands=has_hands)
                    alpha_c = np.where(hand_m > 0, 0, 255).astype(np.uint8)
                    rgba_c = np.dstack([cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), alpha_c])
                    return cur_bb, rgba_c
                return cur_bb, None

            # Refine seed frame first
            seed_refined, seed_rgba = _refine_with_sam(seed_f, sparse_px[seed_f])
            sparse_px[seed_f] = seed_refined
            if seed_rgba is not None:
                sharp = float(cv2.Laplacian(cv2.cvtColor(seed_rgba[:, :, :3], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
                candidate_cutouts.append((sharp, seed_f, seed_refined, seed_rgba))

            # Forward & backward continuous propagation
            for direction in (1, -1):
                cur_bb = sparse_px[seed_f]
                cur_ang = 0.0
                pos = seed_idx_pos
                lost_streak = 0
                while True:
                    nxt_pos = pos + direction
                    if nxt_pos < 0 or nxt_pos >= len(avail_frames):
                        break
                    f_prev = avail_frames[pos]
                    f_curr = avail_frames[nxt_pos]
                    if f_curr in anchor_boxes_px:
                        cur_bb = anchor_boxes_px[f_curr]
                        lost_streak = 0
                    else:
                        new_bb, d_ang, ok_lk = _estimate_affine_step_lk(
                            gray_cache[f_prev], gray_cache[f_curr], cur_bb, w, h
                        )
                        if ok_lk:
                            cur_bb = new_bb
                            cur_ang += d_ang * direction
                            lost_streak = 0
                        else:
                            lost_streak += 1
                            if lost_streak >= 8:
                                break
                    if f_curr in bgr_sam_cache:
                        cur_bb, cut_rgba = _refine_with_sam(f_curr, cur_bb)
                        if cut_rgba is not None:
                            sharp = float(cv2.Laplacian(cv2.cvtColor(cut_rgba[:, :, :3], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
                            candidate_cutouts.append((sharp, f_curr, cur_bb, cut_rgba))
                    sparse_px[f_curr] = cur_bb
                    sparse_angles[f_curr] = cur_ang
                    pos = nxt_pos

            # Convert to dense normalized per-frame bboxes & angles
            sparse_norm = {
                f: (
                    max(0.0, bb[0] / float(w)),
                    max(0.0, bb[1] / float(h)),
                    min(1.0, bb[2] / float(w)),
                    min(1.0, bb[3] / float(h)),
                )
                for f, bb in sparse_px.items()
            }
            dense_norm = _interpolate_dense_bboxes(sparse_norm, n_frames)
            dense_angles = _interpolate_dense_angles(sparse_angles)

            tr.frame_bboxes_norm = dense_norm
            tr.frame_angles_deg = dense_angles
            if dense_norm:
                fa, fd = min(dense_norm.keys()), max(dense_norm.keys())
                tr.frame_appear = fa
                tr.frame_disappear = fd
                tr.t_appear_sec = round(fa / max(fps, 1.0), 2)
                tr.t_disappear_sec = round(fd / max(fps, 1.0), 2)
                tr.intervals = [{"frame_in": fa, "frame_out": fd, "t_in": tr.t_appear_sec, "t_out": tr.t_disappear_sec}]
                total_tracked_frames += len(dense_norm)

            # Select up to `max_harvested_views` temporally diverse, sharpest cutouts
            if candidate_cutouts:
                candidate_cutouts.sort(key=lambda x: x[1])
                if len(candidate_cutouts) > max_harvested_views:
                    n_c = len(candidate_cutouts)
                    selected = []
                    for b_i in range(max_harvested_views):
                        s_i = int(round(b_i * n_c / float(max_harvested_views)))
                        e_i = max(s_i + 1, int(round((b_i + 1) * n_c / float(max_harvested_views))))
                        chunk = candidate_cutouts[s_i:e_i]
                        if chunk:
                            selected.append(max(chunk, key=lambda x: x[0]))
                else:
                    selected = candidate_cutouts
                new_views: List[ObjectObservation] = []
                for sharp, f_i, bb_px, rgba_c in selected:
                    bb_n = (bb_px[0] / float(w), bb_px[1] / float(h), bb_px[2] / float(w), bb_px[3] / float(h))
                    area_n = max(0.001, (bb_n[2] - bb_n[0]) * (bb_n[3] - bb_n[1]))
                    ar = (bb_px[2] - bb_px[0]) / max(1.0, bb_px[3] - bb_px[1])
                    new_views.append(ObjectObservation(
                        frame_idx=int(f_i),
                        time_sec=round(f_i / max(fps, 1.0), 3),
                        bbox_norm=bb_n,
                        area_norm=round(area_n, 4),
                        aspect_ratio=round(ar, 3),
                        sharpness=round(sharp, 1),
                        hand_overlap=0.0,
                        near_hand="RH" if has_hands else "NONE",
                        score=round(sharp, 1),
                        crop_rgba=rgba_c,
                    ))
                tr.harvested_views = new_views
                tr.observations = list(new_views)
                total_cutouts += len(new_views)

        st["seg_backend"] = backend

    if sam_model is not None:
        del sam_model
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"  [SAM-2 Video] Tracked {total_tracked_frames} object-frames, harvested {total_cutouts} clean cutouts, and unloaded SAM-2.", flush=True)
    else:
        print(f"  [LK-Tracker] Continuously tracked {total_tracked_frames} object-frames and harvested {total_cutouts} cutouts.", flush=True)

    return backend
