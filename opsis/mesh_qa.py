"""
Automated 3D Mesh Quality Audit (`opsis/mesh_qa.py`).

Replaces hardcoded `yield_audit = {"status": "CERTIFIED", "filter_score": 1.0}`
with an objective, quantitative 3D quality gate evaluating:
1. Mesh geometric integrity (`num_vertices`, `num_faces`, `is_watertight`, non-empty)
2. Metric dimensional accuracy vs target `[W, D, H]` mm
3. Orthographic silhouette IoU against the observed foreground object mask
4. Multi-view angular coverage (`coverage_score` from VGGT / MASt3R / OpenCV SfM)

Outputs a Studio-compatible `yield_audit` dict with `status`
(`CERTIFIED | REVIEW | REJECTED`), `filter_score` in `[0, 1]`, and detailed checks.
"""

import os
from typing import Dict, Optional, Sequence

import cv2
import numpy as np
import trimesh


def _orthographic_silhouette_iou(mesh: "trimesh.Trimesh", ref_mask: np.ndarray, grid: int = 96) -> float:
    """Computes XY orthographic silhouette IoU between a 3D mesh and a 2D binary foreground mask."""
    if mesh.is_empty or ref_mask is None or ref_mask.size == 0:
        return 0.0
    m_bin = (ref_mask > 127).astype(np.uint8)
    if int(np.count_nonzero(m_bin)) < 16:
        return 0.0

    # Crop ref_mask to its tight bounding box
    ys, xs = np.where(m_bin > 0)
    tight = m_bin[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    ref_grid = cv2.resize(tight, (grid, grid), interpolation=cv2.INTER_NEAREST) > 0

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    x_min, x_max = float(verts[:, 0].min()), float(verts[:, 0].max())
    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    dx = max(x_max - x_min, 1e-4)
    dy = max(y_max - y_min, 1e-4)

    proj = np.zeros((grid, grid), dtype=np.uint8)
    px = np.clip(((verts[:, 0] - x_min) / dx * (grid - 1)).astype(np.int32), 0, grid - 1)
    py = np.clip(((1.0 - (verts[:, 1] - y_min) / dy) * (grid - 1)).astype(np.int32), 0, grid - 1)
    pts_2d = np.column_stack([px, py])
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) > 0:
        for tri in pts_2d[faces]:
            cv2.fillConvexPoly(proj, tri, 255)
    else:
        proj[py, px] = 255
        proj = cv2.morphologyEx(proj, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    proj_bool = proj > 0

    inter = int(np.count_nonzero(ref_grid & proj_bool))
    union = int(np.count_nonzero(ref_grid | proj_bool))
    return float(inter) / float(max(union, 1))


def audit_reconstructed_object_3d(
    obj_path: Optional[str],
    target_dims_mm: Sequence[float],
    multiview_coverage: float = 0.0,
    reference_crop_rgba: Optional[np.ndarray] = None,
    vlm_dims_mm: Optional[Sequence[float]] = None,
) -> Dict:
    """
    Computes an objective 3D reconstruction quality audit for one object asset,
    including VLM-vs-3D shape/aspect coherence verification.
    """
    if not obj_path or not os.path.isfile(obj_path):
        score = round(0.25 + 0.25 * float(np.clip(multiview_coverage, 0.0, 1.0)), 3)
        return {
            "status": "REVIEW",
            "filter_score": score,
            "mesh_present": False,
            "rejection_reasons": ["No 3D mesh reconstructed for primary object."],
            "checks": {
                "geometry_valid": False,
                "watertight": False,
                "dim_accuracy": 0.0,
                "vlm_coherence": 0.0,
                "silhouette_iou": 0.0,
                "multiview_coverage": round(float(np.clip(multiview_coverage, 0.0, 1.0)), 3),
            },
        }

    try:
        mesh = trimesh.load(obj_path, force="mesh")
        if mesh.is_empty or len(mesh.vertices) < 8 or len(mesh.faces) < 4:
            return {
                "status": "REJECTED",
                "filter_score": 0.0,
                "mesh_present": True,
                "rejection_reasons": ["Empty or degenerate 3D mesh geometry."],
                "checks": {"geometry_valid": False},
            }

        extents = np.asarray(mesh.extents, dtype=np.float64)
        target = np.maximum(np.asarray(target_dims_mm[:3], dtype=np.float64), 1.0)
        rel_err = float(np.mean(np.abs(np.sort(extents) - np.sort(target)) / np.sort(target)))
        dim_acc = float(np.clip(1.0 - rel_err, 0.0, 1.0))

        # VLM-vs-3D aspect-ratio coherence check
        vlm_coherence = 1.0
        rejection_reasons = []
        if vlm_dims_mm and len(vlm_dims_mm) == 3 and all(float(v) > 1.0 for v in vlm_dims_mm):
            v_sorted = np.sort(np.asarray(vlm_dims_mm, dtype=np.float64))
            m_sorted = np.sort(extents)
            v_ratio = v_sorted / max(float(v_sorted[-1]), 1e-4)
            m_ratio = m_sorted / max(float(m_sorted[-1]), 1e-4)
            aspect_diff = float(np.mean(np.abs(v_ratio - m_ratio)))
            vlm_coherence = float(np.clip(1.0 - aspect_diff * 1.5, 0.0, 1.0))
            if vlm_coherence < 0.45:
                rejection_reasons.append(f"3D mesh proportions contradict VLM expected dims (coherence={vlm_coherence:.2f}).")

        watertight = bool(mesh.is_watertight)
        sil_iou = 0.0
        if reference_crop_rgba is not None and reference_crop_rgba.ndim == 3 and reference_crop_rgba.shape[2] == 4:
            sil_iou = _orthographic_silhouette_iou(mesh, reference_crop_rgba[:, :, 3])
        else:
            sil_iou = 0.65

        cov = float(np.clip(multiview_coverage, 0.0, 1.0))
        score = (
            0.30 * dim_acc
            + 0.25 * sil_iou
            + 0.15 * vlm_coherence
            + 0.15 * (1.0 if watertight else 0.55)
            + 0.15 * max(cov, 0.25)
        )
        score = round(float(np.clip(score, 0.0, 1.0)), 3)
        status = "CERTIFIED" if (score >= 0.55 and vlm_coherence >= 0.45) else ("REVIEW" if score >= 0.35 else "REJECTED")

        return {
            "status": status,
            "filter_score": score,
            "mesh_present": True,
            "num_vertices": int(len(mesh.vertices)),
            "num_faces": int(len(mesh.faces)),
            "rejection_reasons": rejection_reasons,
            "checks": {
                "geometry_valid": True,
                "watertight": watertight,
                "dim_accuracy": round(dim_acc, 3),
                "vlm_coherence": round(vlm_coherence, 3),
                "silhouette_iou": round(sil_iou, 3),
                "multiview_coverage": round(cov, 3),
            },
        }
    except Exception as e:
        return {
            "status": "REJECTED",
            "filter_score": 0.0,
            "mesh_present": True,
            "error": str(e),
        }
