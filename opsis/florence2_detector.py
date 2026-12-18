"""
Florence-2 Zero-Shot Multi-Object Detector (`src/dynamics/florence2_detector.py`).

Uses Microsoft's open-source `microsoft/Florence-2-base` (0.23B params, 100% free,
no API key, ~0.15s/frame on Colab T4 GPU) with the `<OD>` (Object Detection) task to
discover ALL rigid objects across periodic video keyframes — including objects that
enter mid-clip or late-clip (unboxing, tool changes, multi-object scenes like WD-40).

Detected non-hand object crops are then passed to `VisualObjectIdentifier` (Gemini Vision
or catalog/Wikipedia grounding) to resolve exact brand/model, function, weight (g),
3D dimensions (mm), and minimum robot grip force (N).
"""

import os
from typing import Dict, List, Optional

import cv2
import numpy as np

# Labels to exclude because they represent the human operator rather than manipulated objects
_HUMAN_BODY_LABELS = {
    "person", "human", "man", "woman", "hand", "human hand", "finger",
    "arm", "human arm", "wrist", "forearm", "face", "head", "body",
    "table", "desk", "floor", "wall", "background", "wood", "surface",
}

_FLORENCE_MODEL = None
_FLORENCE_PROCESSOR = None
_FLORENCE_FAILED = False


def unload_florence2() -> None:
    """Releases cached Florence-2 model from GPU & CPU RAM between staged batch passes."""
    global _FLORENCE_MODEL, _FLORENCE_PROCESSOR
    if _FLORENCE_MODEL is not None:
        del _FLORENCE_MODEL
        _FLORENCE_MODEL = None
    _FLORENCE_PROCESSOR = None
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _compute_crop_hsv_hist(bgr_crop: np.ndarray) -> np.ndarray:
    """Computes a normalized 16x16 H-S histogram for visual identity matching across frames."""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def group_detections_into_object_tracks(
    frame_detections: List[Dict],
    fps: float,
    reentry_gap_sec: float = 3.5,
    hist_sim_thresh: float = 0.55,
    max_multi_angles: int = 4,
) -> List[Dict]:
    """
    Groups periodic per-frame detections into distinct physical object tracks while:
    1. NEVER mixing two different objects of the same class (e.g. a blue WD-40 can vs a red can):
       matches detections by label + HSV color histogram similarity (`>= hist_sim_thresh`) and
       spatial continuity on adjacent samples.
    2. Tracking MULTIPLE `[t_in, t_out]` appearance intervals per object when an object enters,
       leaves the scene for `> reentry_gap_sec`, and re-enters later.
    3. Retaining up to `max_multi_angles` distinct views (crops) per object for multi-angle
       identification & web physical grounding.
    """
    tracks: List[Dict] = []
    gap_frames = max(1, int(round(fps * reentry_gap_sec)))

    for fd in sorted(frame_detections, key=lambda x: int(x["frame_idx"])):
        f_idx = int(fd["frame_idx"])
        used_track_ids = set()

        for det in fd.get("detections", []):
            lbl = str(det["label"]).strip()
            lbl_low = lbl.lower()
            hist = det.get("hsv_hist")
            bbox = det.get("bbox", [0, 0, 0, 0])
            cx = 0.5 * (bbox[0] + bbox[2])
            cy = 0.5 * (bbox[1] + bbox[3])

            best_tr = None
            best_score = -1.0
            for tr in tracks:
                if tr["track_id"] in used_track_ids:
                    continue
                if tr["label"].lower() != lbl_low:
                    continue
                sim = 1.0
                if hist is not None and tr.get("hsv_hist") is not None:
                    sim = float(cv2.compareHist(tr["hsv_hist"], hist, cv2.HISTCMP_CORREL))
                if sim < hist_sim_thresh:
                    continue
                # Bonus for spatial proximity on continuous adjacent frames
                dt_f = f_idx - tr["last_frame"]
                dist_px = float(np.hypot(cx - tr["last_cx"], cy - tr["last_cy"]))
                spatial_bonus = 0.25 if (dt_f <= gap_frames and dist_px < 180.0) else 0.0
                score = sim + spatial_bonus
                if score > best_score:
                    best_score = score
                    best_tr = tr

            if best_tr is None:
                tr_id = len(tracks)
                tracks.append({
                    "track_id": tr_id,
                    "label": lbl,
                    "intervals": [{
                        "frame_in": f_idx,
                        "frame_out": f_idx,
                        "t_in": round(f_idx / max(fps, 1.0), 2),
                        "t_out": round(f_idx / max(fps, 1.0), 2),
                    }],
                    "frame_appear": f_idx,
                    "frame_disappear": f_idx,
                    "t_appear_sec": round(f_idx / max(fps, 1.0), 2),
                    "t_disappear_sec": round(f_idx / max(fps, 1.0), 2),
                    "last_frame": f_idx,
                    "last_cx": cx,
                    "last_cy": cy,
                    "hsv_hist": hist,
                    "best_area": det.get("area", 0),
                    "best_frame_idx": f_idx,
                    "best_bbox": bbox,
                    "crop_jpeg": det.get("crop_jpeg", b""),
                    "multi_angle_crops": [{"frame_idx": f_idx, "crop_jpeg": det.get("crop_jpeg", b"")}],
                    "detections_count": 1,
                })
                used_track_ids.add(tr_id)
            else:
                used_track_ids.add(best_tr["track_id"])
                # Start a NEW [t_in, t_out] interval if object was absent for > reentry_gap_sec
                if (f_idx - best_tr["last_frame"]) > gap_frames:
                    best_tr["intervals"].append({
                        "frame_in": f_idx,
                        "frame_out": f_idx,
                        "t_in": round(f_idx / max(fps, 1.0), 2),
                        "t_out": round(f_idx / max(fps, 1.0), 2),
                    })
                else:
                    cur_iv = best_tr["intervals"][-1]
                    cur_iv["frame_out"] = f_idx
                    cur_iv["t_out"] = round(f_idx / max(fps, 1.0), 2)

                best_tr["last_frame"] = f_idx
                best_tr["last_cx"] = cx
                best_tr["last_cy"] = cy
                best_tr["frame_disappear"] = max(best_tr["frame_disappear"], f_idx)
                best_tr["t_disappear_sec"] = round(best_tr["frame_disappear"] / max(fps, 1.0), 2)
                best_tr["detections_count"] += 1
                if det.get("area", 0) > best_tr["best_area"]:
                    best_tr["best_area"] = det.get("area", 0)
                    best_tr["best_frame_idx"] = f_idx
                    best_tr["best_bbox"] = bbox
                    best_tr["crop_jpeg"] = det.get("crop_jpeg", b"")
                # Collect multi-angle views spread across time
                if len(best_tr["multi_angle_crops"]) < max_multi_angles and det.get("crop_jpeg"):
                    best_tr["multi_angle_crops"].append({"frame_idx": f_idx, "crop_jpeg": det["crop_jpeg"]})

    # Drop internal numpy histogram before returning JSON-safe dicts
    for tr in tracks:
        tr.pop("hsv_hist", None)
    return sorted(tracks, key=lambda x: (-x["detections_count"], -x["best_area"]))


class Florence2ObjectDetector:
    """
    Periodic multi-object detector powered by `microsoft/Florence-2-base` on CUDA GPU.
    Gracefully returns `[]` if GPU or model weights are unavailable (CPU offline fallback).
    """

    def __init__(self, model_id: str = "microsoft/Florence-2-base", device: str = "cuda"):
        self.model_id = model_id
        self.device = device

    def _ensure_loaded(self) -> bool:
        global _FLORENCE_MODEL, _FLORENCE_PROCESSOR, _FLORENCE_FAILED
        if _FLORENCE_FAILED:
            return False
        if _FLORENCE_MODEL is not None and _FLORENCE_PROCESSOR is not None:
            return True
        try:
            import torch
            if self.device == "cuda" and not torch.cuda.is_available():
                return False
            from transformers import AutoModelForCausalLM, AutoProcessor

            dtype = torch.float16 if (self.device == "cuda" and torch.cuda.is_available()) else torch.float32
            print(f"  [FLORENCE-2] Loading {self.model_id} on {self.device}...", flush=True)
            _FLORENCE_PROCESSOR = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            _FLORENCE_MODEL = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self.device)
            _FLORENCE_MODEL.eval()
            print("  [OK] Florence-2 loaded for zero-shot multi-object detection!", flush=True)
            return True
        except Exception as e:
            print(f"  [!] Florence-2 unavailable ({e}), falling back to hand-contact snapshots.", flush=True)
            _FLORENCE_FAILED = True
            return False

    def detect_frame(self, bgr_frame: np.ndarray) -> List[Dict]:
        """
        Runs Florence-2 `<OD>` on a single BGR frame and returns non-human object detections:
        `[{"label": str, "bbox": [x0, y0, x1, y1], "crop_jpeg": bytes}, ...]`.
        """
        if not self._ensure_loaded():
            return []
        try:
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            h, w = bgr_frame.shape[:2]

            task_prompt = "<OD>"
            inputs = _FLORENCE_PROCESSOR(text=task_prompt, images=pil_img, return_tensors="pt")
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            inputs = {
                k: (v.to(self.device, dtype=dtype) if v.dtype.is_floating_point else v.to(self.device))
                for k, v in inputs.items()
            }

            with torch.no_grad():
                generated_ids = _FLORENCE_MODEL.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=512,
                    num_beams=3,
                )
            generated_text = _FLORENCE_PROCESSOR.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed = _FLORENCE_PROCESSOR.post_process_generation(
                generated_text, task=task_prompt, image_size=(w, h)
            )
            od = parsed.get("<OD>") or {}
            bboxes = od.get("bboxes") or []
            labels = od.get("labels") or []

            out: List[Dict] = []
            for box, lbl in zip(bboxes, labels):
                clean_lbl = str(lbl).strip().lower()
                if not clean_lbl or clean_lbl in _HUMAN_BODY_LABELS:
                    continue
                x0, y0, x1, y1 = [int(round(v)) for v in box]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(w, x1), min(h, y1)
                bw, bh = x1 - x0, y1 - y0
                if bw < 20 or bh < 20 or (bw * bh) > 0.85 * (w * h):
                    continue
                crop = bgr_frame[y0:y1, x0:x1]
                ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if not ok:
                    continue
                out.append({
                    "label": str(lbl).strip(),
                    "bbox": [x0, y0, x1, y1],
                    "area": bw * bh,
                    "hsv_hist": _compute_crop_hsv_hist(crop),
                    "crop_jpeg": buf.tobytes(),
                })
            return out
        except Exception as e:
            print(f"  [!] Florence-2 frame inference skipped ({e})", flush=True)
            return []

    def scan_video_objects(
        self,
        video_path: str,
        interval_sec: float = 2.0,
        max_frames: int = 16,
    ) -> List[Dict]:
        """
        Periodically scans `video_path` with Florence-2 `<OD>`, grouping detections via
        spatial + HSV appearance continuity into distinct object tracks with multiple
        `[t_in, t_out]` appearance intervals and multi-angle crops.
        """
        if not os.path.isfile(video_path) or not self._ensure_loaded():
            return []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, int(round(fps * interval_sec)))
        if total_frames // step > max_frames:
            step = max(1, total_frames // max_frames)

        frame_detections: List[Dict] = []
        for idx in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            dets = self.detect_frame(frame)
            frame_detections.append({"frame_idx": idx, "detections": dets})
        cap.release()
        return group_detections_into_object_tracks(frame_detections, fps=fps)
