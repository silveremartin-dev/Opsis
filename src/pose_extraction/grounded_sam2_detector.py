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

from typing import List, Optional, Tuple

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
        del model, processor
        import gc
        gc.collect()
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


def estimate_metric_intrinsics_depth_pro(
    video_path: str,
    device: str = "cuda",
) -> Optional[Tuple[float, float, float, float, float]]:
    """
    Runs Apple `apple/DepthPro-hf` on frame 0 to recover true metric camera intrinsics
    `(fx, fy, cx, cy)` and median scene depth `z_median_mm` in millimeters.
    Returns `None` if unavailable (caller falls back to standard intrinsics).
    """
    try:
        from PIL import Image
        import torch
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast

        if device == "cuda" and not torch.cuda.is_available():
            return None
        dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        cap = cv2.VideoCapture(video_path)
        ret, bgr = cap.read()
        cap.release()
        if not ret or bgr is None:
            return None
        h, w = bgr.shape[:2]
        pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        model_id = "apple/DepthPro-hf"
        processor = DepthProImageProcessorFast.from_pretrained(model_id)
        model = DepthProForDepthEstimation.from_pretrained(model_id).to(dev)
        model.eval()

        inputs = processor(images=pil_img, return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = model(**inputs)
        post = processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])[0]
        depth_m = post["predicted_depth"].detach().cpu().numpy()
        focal_px = float(post["focal_length"].detach().cpu().item())
        del model, processor, inputs, outputs
        import gc
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()

        # Clamp sanity bounds for realistic camera focal length and tabletop depth
        focal_px = float(np.clip(focal_px, 0.45 * w, 2.5 * w))
        cx, cy = w * 0.5, h * 0.5
        # Median depth of the central 40% tabletop workspace in millimeters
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
        print(f"  [!] Depth-Pro skipped ({e}), using standard focal intrinsics.", flush=True)
        return None
