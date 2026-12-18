"""
Grounded-SAM-2 Object Detector & Depth-Pro Metric Camera Calibrator
(`src/pose_extraction/grounded_sam2_detector.py`).

Pure-PyTorch (`transformers`) SOTA perception modules:
1. `detect_object_box_grounding_dino`: uses `IDEA-Research/grounding-dino-tiny` to locate
   the exact 2D bounding box of the manipulated workpiece by text prompt (e.g. "padlock",
   "game controller", "metal cylinder") on clean early frames — eliminating hand-as-object
   segmentation errors.
2. `estimate_metric_intrinsics_depth_pro`: uses Apple `apple/DepthPro-hf` on a single keyframe
   to recover true metric focal length `(fx, fy)` and absolute scene depth in millimeters
   (replacing heuristic `0.85 * W` focal guesses).
"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def detect_object_box_grounding_dino(
    video_path: str,
    object_text_prompt: str,
    sample_frames: Optional[List[int]] = None,
    device: str = "cuda",
    score_threshold: float = 0.28,
) -> Optional[Tuple[int, List[int], float]]:
    """
    Runs `IDEA-Research/grounding-dino-tiny` on clean early keyframes to find the highest-
    confidence 2D bounding box `[x0, y0, x1, y1]` matching `object_text_prompt`.
    Returns `(best_frame_idx, [x0, y0, x1, y1], confidence)` or `None` if unavailable.
    """
    try:
        from PIL import Image
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        model_id = "IDEA-Research/grounding-dino-tiny"
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(dev)
        model.eval()

        # GroundingDINO requires lowercase period-terminated text queries
        clean_prompt = object_text_prompt.strip().lower()
        if not clean_prompt.endswith("."):
            clean_prompt = clean_prompt + "."

        cap = cv2.VideoCapture(video_path)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        check_idxs = sample_frames or sorted(
            {0, min(5, n_frames - 1), min(15, n_frames - 1), n_frames // 4, n_frames // 2}
        )

        best_res = None
        for f_idx in check_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ret, bgr = cap.read()
            if not ret or bgr is None:
                continue
            pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inputs = processor(images=pil_img, text=clean_prompt, return_tensors="pt").to(dev)
            with torch.no_grad():
                outputs = model(**inputs)
            try:
                res = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=score_threshold,
                    text_threshold=score_threshold,
                    target_sizes=[(h, w)],
                )[0]
            except TypeError:
                res = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    box_threshold=score_threshold,
                    text_threshold=score_threshold,
                    target_sizes=[(h, w)],
                )[0]
            boxes = res["boxes"].detach().cpu().numpy()
            scores = res["scores"].detach().cpu().numpy()
            if len(scores) > 0:
                top_i = int(np.argmax(scores))
                sc = float(scores[top_i])
                box = [int(round(v)) for v in boxes[top_i].tolist()]
                # Reject full-frame background boxes (> 85% of frame area)
                bw = max(1, box[2] - box[0])
                bh = max(1, box[3] - box[1])
                if (bw * bh) / float(w * h) < 0.85:
                    if best_res is None or sc > best_res[2]:
                        best_res = (int(f_idx), box, round(sc, 3))
        cap.release()
        if dev == "cuda":
            torch.cuda.empty_cache()
        if best_res is not None:
            print(
                f"  [Grounded-SAM2] Found '{object_text_prompt}' at frame {best_res[0]}, "
                f"box={best_res[1]} (conf={best_res[2]:.2f})",
                flush=True,
            )
        return best_res
    except Exception as e:
        print(f"  [!] GroundingDINO skipped ({e}), using grasp-point prompt.", flush=True)
        return None


_DEPTH_PRO_MODEL = None
_DEPTH_PRO_PROC = None
_DEPTH_PRO_DEV = None
_DEPTH_PRO_FAILED = False


def unload_depth_pro() -> None:
    """Releases cached Depth-Pro model from GPU & CPU RAM between staged batch passes."""
    global _DEPTH_PRO_MODEL, _DEPTH_PRO_PROC, _DEPTH_PRO_DEV
    if _DEPTH_PRO_MODEL is not None:
        del _DEPTH_PRO_MODEL
        _DEPTH_PRO_MODEL = None
    _DEPTH_PRO_PROC = None
    _DEPTH_PRO_DEV = None
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_depth_pro(device: str = "cuda"):
    """Loads Apple `apple/DepthPro-hf` ONCE and caches it until `unload_depth_pro()`."""
    global _DEPTH_PRO_MODEL, _DEPTH_PRO_PROC, _DEPTH_PRO_DEV, _DEPTH_PRO_FAILED
    if _DEPTH_PRO_FAILED:
        return None, None, None
    if _DEPTH_PRO_MODEL is not None and _DEPTH_PRO_PROC is not None:
        return _DEPTH_PRO_PROC, _DEPTH_PRO_MODEL, _DEPTH_PRO_DEV
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        return None, None, None
    dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    from transformers import DepthProForDepthEstimation
    try:
        from transformers import DepthProImageProcessor as _DPProc
    except ImportError:
        from transformers import DepthProImageProcessorFast as _DPProc

    model_id = "apple/DepthPro-hf"
    print(f"  [Depth-Pro] Loading {model_id} ONCE on {dev}...", flush=True)
    _DEPTH_PRO_PROC = _DPProc.from_pretrained(model_id)
    _DEPTH_PRO_MODEL = DepthProForDepthEstimation.from_pretrained(model_id).to(dev)
    _DEPTH_PRO_MODEL.eval()
    _DEPTH_PRO_DEV = dev
    return _DEPTH_PRO_PROC, _DEPTH_PRO_MODEL, _DEPTH_PRO_DEV


def estimate_metric_intrinsics_depth_pro(
    video_path: str,
    device: str = "cuda",
) -> Optional[Tuple[float, float, float, float, float]]:
    """
    Runs Apple `apple/DepthPro-hf` on frame 0 to recover true metric camera intrinsics
    `(fx, fy, cx, cy)` and median scene depth `z_median_mm` in millimeters.
    Returns `None` if unavailable (caller falls back to standard intrinsics).
    """
    global _DEPTH_PRO_FAILED
    if _DEPTH_PRO_FAILED:
        return None
    try:
        from PIL import Image
        import torch

        processor, model, dev = _load_depth_pro(device=device)
        if model is None:
            return None

        cap = cv2.VideoCapture(video_path)
        ret, bgr = cap.read()
        cap.release()
        if not ret or bgr is None:
            return None
        h, w = bgr.shape[:2]
        pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        inputs = processor(images=pil_img, return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = model(**inputs)
        post = processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])[0]
        depth_m = post["predicted_depth"].detach().cpu().numpy()
        focal_px = float(post["focal_length"].detach().cpu().item())
        del inputs, outputs
        if dev == "cuda":
            torch.cuda.empty_cache()

        focal_px = float(np.clip(focal_px, 0.45 * w, 2.5 * w))
        cx, cy = w * 0.5, h * 0.5
        y0, y1 = int(h * 0.30), int(h * 0.70)
        x0, x1 = int(w * 0.30), int(w * 0.70)
        z_med_mm = float(np.clip(np.median(depth_m[y0:y1, x0:x1]) * 1000.0, 250.0, 1800.0))

        print(
            f"  [Depth-Pro] Calibrated true metric focal={focal_px:.1f}px, "
            f"tabletop Z_median={z_med_mm:.0f}mm",
            flush=True,
        )
        return focal_px, focal_px, cx, cy, z_med_mm
    except Exception as e:
        _DEPTH_PRO_FAILED = True
        print(f"  [!] Depth-Pro skipped ({e}), using standard focal intrinsics for remaining clips.", flush=True)
        return None


def estimate_per_object_metric_depths(
    video_path: str,
    track_bboxes_by_frame: Dict[str, Dict[int, Tuple[float, float, float, float]]],
    device: str = "cuda",
    max_keyframes: int = 3,
) -> Optional[Tuple[float, float, float, float, float, Dict[str, float]]]:
    """
    Runs Apple `Depth-Pro` on up to `max_keyframes` where the most objects are
    co-visible and extracts:
      `(fx, fy, cx, cy, z_global_mm, per_object_median_depth_mm)`
    so the Global Relative Metric Scale Graph receives true per-object depths
    instead of a single shared depth plane.
    """
    global _DEPTH_PRO_FAILED
    if _DEPTH_PRO_FAILED or not track_bboxes_by_frame:
        return None
    try:
        from PIL import Image
        import torch

        processor, model, dev = _load_depth_pro(device=device)
        if model is None:
            return None

        # Pick frames with highest number of co-visible tracks
        frame_counts: Dict[int, int] = {}
        for fdict in track_bboxes_by_frame.values():
            for f_i in fdict.keys():
                frame_counts[f_i] = frame_counts.get(f_i, 0) + 1
        ranked_frames = [f for f, _ in sorted(frame_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_keyframes]]
        if not ranked_frames:
            ranked_frames = [0]

        cap = cv2.VideoCapture(video_path)
        focals: List[float] = []
        global_depths: List[float] = []
        obj_depths: Dict[str, List[float]] = {tid: [] for tid in track_bboxes_by_frame}
        w, h = 1280, 720

        for f_idx in ranked_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ret, bgr = cap.read()
            if not ret or bgr is None:
                continue
            h, w = bgr.shape[:2]
            pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inputs = processor(images=pil_img, return_tensors="pt").to(dev)
            with torch.no_grad():
                outputs = model(**inputs)
            post = processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])[0]
            depth_mm = post["predicted_depth"].detach().cpu().numpy() * 1000.0
            focals.append(float(np.clip(post["focal_length"].detach().cpu().item(), 0.45 * w, 2.5 * w)))
            global_depths.append(float(np.clip(np.median(depth_mm[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)]), 250.0, 1800.0)))

            for tid, fdict in track_bboxes_by_frame.items():
                if f_idx not in fdict:
                    continue
                x1, y1, x2, y2 = fdict[f_idx]
                px1, py1 = max(0, int(x1 * w)), max(0, int(y1 * h))
                px2, py2 = min(w, int(x2 * w)), min(h, int(y2 * h))
                if px2 - px1 >= 8 and py2 - py1 >= 8:
                    roi = depth_mm[py1:py2, px1:px2]
                    z_obj = float(np.clip(np.median(roi), 180.0, 2200.0))
                    obj_depths[tid].append(z_obj)

        cap.release()
        if dev == "cuda":
            torch.cuda.empty_cache()

        if not focals:
            return None
        fx = float(np.median(focals))
        z_glob = float(np.median(global_depths)) if global_depths else 750.0
        per_obj = {tid: round(float(np.median(zs)), 1) for tid, zs in obj_depths.items() if zs}
        print(f"  [Depth-Pro] Multi-keyframe calibration: fx={fx:.1f}px, Z_global={z_glob:.0f}mm, {len(per_obj)} object depths", flush=True)
        return fx, fx, w * 0.5, h * 0.5, z_glob, per_obj
    except Exception as e:
        _DEPTH_PRO_FAILED = True
        print(f"  [!] Depth-Pro per-object depth skipped ({e})", flush=True)
        return None
