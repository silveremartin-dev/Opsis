"""
Cross-Cut Visual Embedding Re-Identification (`opsis/visual_reid.py`).

Matches physical objects across hard scene cuts (0-cut shots) by fusing:
1. Visual appearance embeddings:
   - Primary SOTA brick: Meta **DINOv2** (`facebook/dinov2-small` via HuggingFace
     `transformers` on CUDA GPU) L2-normalized CLS embeddings averaged across all
     harvested multi-angle crops of an object.
   - Offline CPU/GPU fallback: Multi-space HSV + CIELAB masked color histogram +
     Hu shape moments + aspect ratio L2-normalized descriptor.
2. Semantic family compatibility (`_semantic_object_family`).
3. Metric scale consistency (prevents merging a 200 mm box with a 60 mm inner
   item even if colors overlap).

When the same physical object is re-identified across shots, its harvested views
are aggregated across all shots so Shot 1 (front) + Shot 3 (back/side) produce a
more complete 360-degree 3D asset.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from opsis.scene_object_registry import _semantic_object_family

_DINO_MODEL = None
_DINO_PROC = None
_DINO_FAILED = False


def unload_dinov2() -> None:
    """Releases cached DINOv2 model from GPU & CPU RAM after cross-cut Re-ID."""
    global _DINO_MODEL, _DINO_PROC
    if _DINO_MODEL is not None:
        del _DINO_MODEL
        _DINO_MODEL = None
    _DINO_PROC = None
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_dinov2_gpu():
    """Lazily loads `facebook/dinov2-small` on CUDA GPU; returns `(proc, model)` or `(None, None)`."""
    global _DINO_MODEL, _DINO_PROC, _DINO_FAILED
    if _DINO_FAILED:
        return None, None
    if _DINO_MODEL is not None and _DINO_PROC is not None:
        return _DINO_PROC, _DINO_MODEL
    try:
        import torch
        if not torch.cuda.is_available():
            _DINO_FAILED = True
            return None, None
        from transformers import AutoImageProcessor, AutoModel

        model_id = "facebook/dinov2-small"
        _DINO_PROC = AutoImageProcessor.from_pretrained(model_id)
        _DINO_MODEL = AutoModel.from_pretrained(model_id).to("cuda").eval()
        print(f"  [ReID:DINOv2] Loaded {model_id} on CUDA GPU", flush=True)
        return _DINO_PROC, _DINO_MODEL
    except Exception as e:
        print(f"  [!] DINOv2 Re-ID unavailable ({e}), using color-shape fallback.", flush=True)
        _DINO_FAILED = True
        return None, None


def _compute_color_shape_embedding(crop_rgba: np.ndarray) -> np.ndarray:
    """Deterministic L2-normalized HSV + Lab + shape descriptor for offline visual Re-ID."""
    rgb = crop_rgba[:, :, :3]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = (crop_rgba[:, :, 3] > 127).astype(np.uint8) * 255 if crop_rgba.shape[2] == 4 else None

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_hsv = cv2.calcHist([hsv], [0, 1], mask, [12, 8], [0, 180, 0, 256]).flatten()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h_lab = cv2.calcHist([lab], [1, 2], mask, [8, 8], [0, 256, 0, 256]).flatten()

    # Normalize each block independently before concatenation
    h_hsv = h_hsv / max(float(np.linalg.norm(h_hsv)), 1e-6)
    h_lab = h_lab / max(float(np.linalg.norm(h_lab)), 1e-6)

    h_c, w_c = rgb.shape[:2]
    ar = np.array([float(w_c) / max(1.0, float(h_c))], dtype=np.float32) * 0.25
    vec = np.concatenate([h_hsv.astype(np.float32), h_lab.astype(np.float32), ar])
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def compute_object_visual_embedding(
    crops_rgba: Sequence[np.ndarray],
    use_gpu: bool = False,
) -> Tuple[Optional[np.ndarray], str]:
    """
    Computes a single L2-normalized visual identity embedding averaged across an
    object's harvested RGBA crops. Returns `(embedding, backend_name)`.
    """
    valid = [c for c in crops_rgba if c is not None and getattr(c, "ndim", 0) == 3 and c.shape[0] >= 12 and c.shape[1] >= 12]
    if not valid:
        return None, "none"

    if use_gpu:
        proc, model = _load_dinov2_gpu()
        if proc is not None and model is not None:
            try:
                from PIL import Image
                import torch

                pil_imgs = []
                for c in valid[:6]:
                    rgb = c[:, :, :3].astype(np.float32)
                    if c.shape[2] == 4:
                        alpha = c[:, :, 3:4].astype(np.float32) / 255.0
                        rgb = rgb * alpha + 255.0 * (1.0 - alpha)
                    pil_imgs.append(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)))
                inputs = proc(images=pil_imgs, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model(**inputs)
                    cls_emb = out.last_hidden_state[:, 0, :].float().cpu().numpy()
                mean_emb = np.mean(cls_emb, axis=0)
                norm = float(np.linalg.norm(mean_emb))
                return (mean_emb / max(norm, 1e-6)).astype(np.float32), "dinov2_small"
            except Exception:
                pass

    embs = [_compute_color_shape_embedding(c) for c in valid[:6]]
    mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
    norm = float(np.linalg.norm(mean_emb))
    return (mean_emb / max(norm, 1e-6)).astype(np.float32), "hsv_lab_shape"


def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    """Computes cosine similarity in `[-1, 1]` between two L2-normalized vectors."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def _metric_scale_compatible(dims_a: Optional[Sequence[float]], dims_b: Optional[Sequence[float]], max_ratio: float = 2.0) -> bool:
    """Checks whether two objects' largest metric dimensions are within `max_ratio`."""
    if not dims_a or not dims_b or len(dims_a) < 3 or len(dims_b) < 3:
        return True
    ma = max(float(v) for v in dims_a)
    mb = max(float(v) for v in dims_b)
    if ma <= 1.0 or mb <= 1.0:
        return True
    ratio = max(ma, mb) / min(ma, mb)
    return ratio <= max_ratio


def _parent_video_key(shot_id: str) -> str:
    """Extracts parent video identifier from a shot ID (e.g. `yt_ABC_shot1_0s_9s` -> `yt_ABC`)."""
    s = (shot_id or "").strip()
    if "_shot" in s:
        return s.split("_shot")[0]
    return s


def _is_generic_placeholder(family: str) -> bool:
    f = (family or "").lower().strip()
    return f.startswith("scene_object") or f.startswith("object_") or f in ("", "object", "unknown", "workpiece")


def reidentify_objects_multimodal(
    shot_tracks: List[Dict],
    use_gpu: bool = False,
    visual_sim_thresh: float = 0.78,
    same_family_visual_floor: float = 0.45,
) -> Tuple[List[Dict], str]:
    """
    Re-identifies physical objects across multiple 0-cut shots using fused:
      - Parent-video grouping (never merges distinct YouTube videos unless explicitly same parent)
      - Visual embedding cosine similarity (DINOv2 on GPU, HSV+Lab+Shape fallback)
      - Semantic family compatibility (ignoring generic `scene_object_*` placeholders)
      - Metric scale compatibility (`<= 2.0x` max dimension ratio)

    Returns `(global_objects, reid_backend_used)`.
    """
    global_records: List[Dict] = []
    global_embs: List[Optional[np.ndarray]] = []
    global_dims: List[Optional[List[float]]] = []
    global_parents: List[str] = []
    backend_used = "semantic_only"

    for entry in shot_tracks:
        shot_id = entry["shot_id"]
        parent_key = _parent_video_key(shot_id)
        for tr in entry["tracks"]:
            fam = _semantic_object_family(tr.label)
            generic_fam = _is_generic_placeholder(fam)
            crops = [v.crop_rgba for v in (tr.harvested_views or []) if getattr(v, "crop_rgba", None) is not None]
            emb, b_name = compute_object_visual_embedding(crops, use_gpu=use_gpu)
            if b_name != "none":
                backend_used = b_name

            tr_dims = list(tr.dims_mm) if getattr(tr, "dims_mm", None) else None

            best_idx = None
            best_score = -1.0
            for idx, rec in enumerate(global_records):
                # Only merge across shots belonging to the SAME parent video
                if global_parents[idx] != parent_key:
                    continue
                if not _metric_scale_compatible(global_dims[idx], tr_dims):
                    continue
                same_fam = (not generic_fam) and (rec["family"] == fam)
                sim = cosine_similarity(global_embs[idx], emb) if (global_embs[idx] is not None and emb is not None) else None

                matched = False
                score = 0.0
                if sim is not None:
                    if same_fam and sim >= same_family_visual_floor:
                        matched = True
                        score = sim + 0.25
                    elif sim >= visual_sim_thresh:
                        matched = True
                        score = sim
                elif same_fam:
                    # Pure metadata tracks without RGBA crops (e.g. unit tests) fall back to family match
                    matched = True
                    score = 0.50

                if matched and score > best_score:
                    best_score = score
                    best_idx = idx

            shot_rec = {
                "shot_id": shot_id,
                "track_id": tr.track_id,
                "frame_appear": int(tr.frame_appear),
                "frame_disappear": int(tr.frame_disappear),
                "t_appear_sec": float(tr.t_appear_sec),
                "t_disappear_sec": float(tr.t_disappear_sec),
                "harvested_views": len(tr.harvested_views or []),
            }

            if best_idx is None:
                global_records.append({
                    "global_object_id": f"opsis_obj_{len(global_records)}",
                    "parent_video": parent_key,
                    "family": fam,
                    "label": tr.label,
                    "shots": [shot_rec],
                    "total_harvested_views": len(tr.harvested_views or []),
                    "is_manipulated": bool(tr.is_manipulated),
                    "reid_backend": b_name if b_name != "none" else "semantic_only",
                    "reid_confidence": 1.0,
                })
                global_embs.append(emb)
                global_dims.append(tr_dims)
                global_parents.append(parent_key)
            else:
                rec = global_records[best_idx]
                rec["shots"].append(shot_rec)
                rec["total_harvested_views"] += len(tr.harvested_views or [])
                rec["is_manipulated"] = bool(rec["is_manipulated"] or tr.is_manipulated)
                rec["reid_confidence"] = round(min(1.0, float(best_score)), 3)
                # Running average of visual embedding for stronger multi-shot prototype
                if emb is not None and global_embs[best_idx] is not None and emb.shape == global_embs[best_idx].shape:
                    avg = 0.5 * (global_embs[best_idx] + emb)
                    global_embs[best_idx] = avg / max(float(np.linalg.norm(avg)), 1e-6)
                elif emb is not None:
                    global_embs[best_idx] = emb

    return global_records, backend_used
