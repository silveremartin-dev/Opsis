"""
Multi-Object Relative Metric Scale Graph (`opsis/metric_scale_graph.py`).

Jointly solves the physical metric scale (in millimeters) of ALL objects in a
video scene by combining:
1. Unary metric anchors (with confidence weights):
   - Adult human palm ruler (`~86 mm` when `has_hands=True`)
   - Verified manufacturer web / catalog specifications
   - Depth-Pro metric pinhole projection (`max(bw_px, bh_px) * Z_mm / fx`)
   - VLM visual dimension estimates
2. Pairwise co-visibility relative-size constraints:
   Whenever Object A and Object B are observed together on the same video frame `t`,
   their observed pixel extents constrain their physical size ratio:
       `ln(S_A) - ln(S_B) = ln((px_A * Z_A) / (px_B * Z_B))`
3. Optional multi-view geometry aspect ratios (`VGGT / MASt3R / OpenCV SfM`)
   to refine the `[W, D, H]` proportions of each object.

Solved via closed-form weighted log-linear least squares so every ungrounded
secondary object inherits accurate metric dimensions from co-visible anchored
objects (hands, known products, or Depth-Pro).
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ScaleNodeInput:
    """Input metric priors and 2D observations for one object track in the scene."""

    object_id: str
    prior_dims_mm: List[float]
    prior_source: str  # "hand_ruler" | "web_spec" | "depth_pro" | "vlm_estimate" | "default"
    prior_confidence: float  # [0.05, 1.0]
    frame_bboxes_norm: Dict[int, Tuple[float, float, float, float]]  # frame_idx -> (x1, y1, x2, y2)
    median_depth_mm: Optional[float] = None
    multiview_aspect_ratios: Optional[List[float]] = None  # [1.0, D/W, H/W]


def _bbox_max_px(bbox_norm: Tuple[float, float, float, float], img_w: int, img_h: int) -> float:
    bw = abs(float(bbox_norm[2]) - float(bbox_norm[0])) * float(img_w)
    bh = abs(float(bbox_norm[3]) - float(bbox_norm[1])) * float(img_h)
    return max(bw, bh, 1.0)


def prior_weight_from_source(source: str, confidence: float = 0.7) -> float:
    """Maps a prior provenance string to its anchor weight in the log-scale graph."""
    s = (source or "").lower()
    if any(k in s for k in ("manufacturer_spec", "curated_manifest", "web", "catalog", "verified")):
        base = 0.98
    elif "hand_ruler" in s:
        base = 0.95
    elif "vlm" in s or "gemini" in s:
        base = 0.85
    elif "depth_pro" in s:
        base = 0.65
    else:
        base = 0.15
    return max(0.05, base * float(np.clip(confidence, 0.1, 1.0)))


def solve_scene_relative_scales(
    nodes: Sequence[ScaleNodeInput],
    img_w: int = 1280,
    img_h: int = 720,
    fx: Optional[float] = None,
    z_ref_mm: Optional[float] = None,
    pairwise_weight_scale: float = 0.65,
) -> Tuple[Dict[str, List[float]], Dict]:
    """
    Solves the global weighted log-linear metric scale graph across all scene objects.

    Returns:
      - `solved_dims_by_id`: `{object_id: [W_mm, D_mm, H_mm]}`
      - `audit`: diagnostic dict with pairwise edge count, scale adjustments, and anchor summary.
    """
    n = len(nodes)
    if n == 0:
        return {}, {"num_nodes": 0, "num_pairwise_edges": 0, "adjustments": {}}

    rows_A: List[np.ndarray] = []
    rows_b: List[float] = []
    rows_w: List[float] = []

    # 1. Unary anchor equations: x_i = ln(max_dim_i)
    for i, node in enumerate(nodes):
        dims = [max(5.0, float(d)) for d in (node.prior_dims_mm or [60.0, 40.0, 60.0])]
        s_prior = max(dims)
        w_prior = prior_weight_from_source(node.prior_source, node.prior_confidence)

        e = np.zeros(n, dtype=np.float64)
        e[i] = 1.0
        rows_A.append(e)
        rows_b.append(math.log(s_prior))
        rows_w.append(w_prior)

        # Optional Depth-Pro / pinhole optical anchor when fx & depth are known
        if fx and fx > 50.0 and (node.median_depth_mm or z_ref_mm) and node.frame_bboxes_norm:
            z_mm = float(node.median_depth_mm or z_ref_mm)
            px_vals = [_bbox_max_px(bb, img_w, img_h) for bb in node.frame_bboxes_norm.values()]
            if px_vals:
                px_med = float(np.median(px_vals))
                s_opt = float(np.clip(px_med * z_mm / float(fx), 10.0, 800.0))
                w_opt = 0.35 if node.median_depth_mm else 0.15
                rows_A.append(e.copy())
                rows_b.append(math.log(s_opt))
                rows_w.append(w_opt)

    # 2. Pairwise co-visibility relative-size equations: x_i - x_j = ln(ratio_ij)
    pairwise_edges: List[Dict] = []
    for i in range(n):
        for j in range(i + 1, n):
            common_frames = sorted(set(nodes[i].frame_bboxes_norm.keys()) & set(nodes[j].frame_bboxes_norm.keys()))
            if not common_frames:
                continue
            ratios = []
            z_i = float(nodes[i].median_depth_mm or z_ref_mm or 650.0)
            z_j = float(nodes[j].median_depth_mm or z_ref_mm or 650.0)
            depth_ratio = float(np.clip(z_i / max(z_j, 1.0), 0.4, 2.5))
            for f_idx in common_frames:
                px_i = _bbox_max_px(nodes[i].frame_bboxes_norm[f_idx], img_w, img_h)
                px_j = _bbox_max_px(nodes[j].frame_bboxes_norm[f_idx], img_w, img_h)
                ratios.append((px_i / max(px_j, 1.0)) * depth_ratio)
            med_ratio = float(np.clip(np.median(ratios), 0.1, 10.0))
            w_edge = pairwise_weight_scale * min(1.5, math.sqrt(len(common_frames)) / 2.0)

            e = np.zeros(n, dtype=np.float64)
            e[i] = 1.0
            e[j] = -1.0
            rows_A.append(e)
            rows_b.append(math.log(med_ratio))
            rows_w.append(w_edge)
            pairwise_edges.append({
                "obj_a": nodes[i].object_id,
                "obj_b": nodes[j].object_id,
                "co_visible_frames": len(common_frames),
                "median_size_ratio": round(med_ratio, 3),
                "weight": round(w_edge, 3),
            })

    # Solve weighted least squares: (A^T W A + eps I) x = A^T W b
    A = np.stack(rows_A, axis=0)
    b = np.asarray(rows_b, dtype=np.float64)
    W = np.asarray(rows_w, dtype=np.float64)
    AW = A * W[:, None]
    H_mat = AW.T @ A + np.eye(n, dtype=np.float64) * 1e-6
    rhs = AW.T @ b
    x_sol = np.linalg.solve(H_mat, rhs)

    solved_dims: Dict[str, List[float]] = {}
    adjustments: Dict[str, Dict] = {}
    for i, node in enumerate(nodes):
        dims = [max(5.0, float(d)) for d in (node.prior_dims_mm or [60.0, 40.0, 60.0])]
        old_max = max(dims)
        new_max = float(np.clip(math.exp(float(x_sol[i])), 8.0, 1200.0))
        scale_factor = new_max / max(old_max, 1e-3)
        # Guard high-confidence manufacturer/curated/VLM/web product priors against wild close-up optical distortion
        src_l = (node.prior_source or "").lower()
        is_trusted_spec = any(k in src_l for k in ("manufacturer_spec", "curated_manifest", "vlm", "gemini", "web", "catalog", "verified"))
        if node.prior_confidence >= 0.75 and is_trusted_spec:
            scale_factor = float(np.clip(scale_factor, 0.78, 1.30))
            new_max = old_max * scale_factor

        # Only blend noisy SfM aspect ratios when the prior is NOT a trusted manufacturer/VLM product spec
        if not is_trusted_spec and node.multiview_aspect_ratios and len(node.multiview_aspect_ratios) == 3:
            mv = [max(0.15, float(v)) for v in node.multiview_aspect_ratios]
            mv_max = max(mv)
            mv_dims = [new_max * (v / mv_max) for v in mv]
            scaled = [0.65 * (d * scale_factor) + 0.35 * md for d, md in zip(dims, mv_dims)]
        else:
            scaled = [d * scale_factor for d in dims]

        solved_dims[node.object_id] = [round(float(np.clip(v, 5.0, 1200.0)), 1) for v in scaled]
        adjustments[node.object_id] = {
            "prior_source": node.prior_source,
            "prior_max_mm": round(old_max, 1),
            "solved_max_mm": round(new_max, 1),
            "scale_factor": round(scale_factor, 3),
        }

    audit = {
        "num_nodes": n,
        "num_pairwise_edges": len(pairwise_edges),
        "pairwise_edges": pairwise_edges,
        "adjustments": adjustments,
    }
    return solved_dims, audit
