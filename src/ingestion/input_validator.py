"""
Video Input Pre-Control Validator (`src/ingestion/input_validator.py`).

Validates raw or sliced demonstration clips BEFORE they are made available for
3D pose extraction or displayed in Praxis Studio's active clip catalog.

Implements 5 deterministic input quality gates:
1. `continuous_shot`: Single continuous camera shot with 0 hard scene cuts
   (HSV histogram correlation >= threshold) and valid duration.
2. `hands_present`: Human hands clearly visible across the clip
   (dual YCrCb+HSV chromatic skin clusters or MediaPipe hand landmarks).
3. `object_manipulated`: Rigid object / workpiece visibly present and actively
   manipulated in the hand interaction zone (non-skin edge/texture structure + motion).
4. `hand_scale_framing`: Hands are neither too far (microscopic) nor too close
   (cropped extreme macro) — framing span within ergonomic tabletop bounds.
5. `front_view_pov`: Front / egocentric tabletop camera viewpoint where hands
   enter from the lower/lateral tabletop workspace rather than upside-down 3rd-person.
"""

from dataclasses import asdict, dataclass, field
import os
from typing import Dict, List, Optional
import cv2
import numpy as np


@dataclass
class ValidationCheck:
    """Single pass/fail validation criterion with human-readable badge metadata."""

    key: str
    label: str
    passed: bool
    value: str
    threshold: str
    detail: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class InputValidationReport:
    """Structured pre-control validation report for a video clip."""

    status: str  # "PASSED" or "REJECTED"
    passed: bool
    score: float  # 0.0 .. 1.0
    checks: List[ValidationCheck] = field(default_factory=list)
    rejection_reasons: List[str] = field(default_factory=list)
    metrics: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "passed": self.passed,
            "score": round(float(self.score), 4),
            "checks": [c.to_dict() for c in self.checks],
            "rejection_reasons": list(self.rejection_reasons),
            "metrics": dict(self.metrics),
        }


class VideoInputValidator:
    """
    Runs the 5-gate input pre-control audit on any video file (.mp4) before
    making it available in Praxis Studio or downstream 3D solvers.
    """

    def __init__(
        self,
        sample_interval_sec: float = 0.5,
        max_samples: int = 120,
        cut_correlation_threshold: float = 0.55,
        min_duration_sec: float = 1.5,
        min_hand_presence_ratio: float = 0.55,
        min_skin_area_ratio: float = 0.025,
        max_skin_area_ratio: float = 0.55,
        min_object_edge_density: float = 0.025,
        min_motion_energy: float = 0.6,
        min_front_view_ratio: float = 0.45,
    ):
        self.sample_interval_sec = sample_interval_sec
        self.max_samples = max_samples
        self.cut_correlation_threshold = cut_correlation_threshold
        self.min_duration_sec = min_duration_sec
        self.min_hand_presence_ratio = min_hand_presence_ratio
        self.min_skin_area_ratio = min_skin_area_ratio
        self.max_skin_area_ratio = max_skin_area_ratio
        self.min_object_edge_density = min_object_edge_density
        self.min_motion_energy = min_motion_energy
        self.min_front_view_ratio = min_front_view_ratio

    @staticmethod
    def _segment_skin_mask(bgr_small: np.ndarray) -> np.ndarray:
        """Dual YCrCb + HSV skin mask robust across indoor tabletop lighting."""
        hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2YCrCb)
        mask_ycrcb = cv2.inRange(ycrcb, np.array([40, 135, 82]), np.array([255, 178, 128]))
        mask_hsv = cv2.inRange(hsv, np.array([0, 22, 42]), np.array([24, 220, 255]))
        skin = cv2.bitwise_and(mask_ycrcb, mask_hsv)
        kernel = np.ones((3, 3), np.uint8)
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
        return skin

    def validate_video(self, video_path: str) -> InputValidationReport:
        """
        Inspects a video file and evaluates all 5 pre-control gates.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video stream: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0.0

        # Uniformly sample up to `max_samples` frames across the clip
        step_frames = max(1, int(round(fps * self.sample_interval_sec)))
        if total_frames > 0:
            step_frames = max(step_frames, max(1, total_frames // self.max_samples))

        prev_hist = None
        prev_gray = None
        cut_count = 0
        min_hist_corr = 1.0

        hand_flags: List[bool] = []
        skin_ratios: List[float] = []
        hand_span_ratios: List[float] = []
        object_edge_densities: List[float] = []
        motion_energies: List[float] = []
        front_view_flags: List[bool] = []

        frame_idx = 0
        sampled = 0
        while True:
            ret = cap.grab()
            if not ret:
                break
            if frame_idx % step_frames == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                sampled += 1
                small = cv2.resize(frame, (160, 90))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

                # 1. Shot continuity via HSV 2D histogram correlation
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
                if prev_hist is not None:
                    corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    min_hist_corr = min(min_hist_corr, corr)
                    if corr < self.cut_correlation_threshold:
                        cut_count += 1
                prev_hist = hist

                # Motion energy
                if prev_gray is not None:
                    motion = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                    motion_energies.append(motion)
                prev_gray = gray

                # 2. Hand presence & 4. Hand scale / framing
                skin = self._segment_skin_mask(small)
                skin_px = int(np.count_nonzero(skin))
                skin_ratio = skin_px / (160.0 * 90.0)
                skin_ratios.append(skin_ratio)
                has_hand = skin_ratio >= self.min_skin_area_ratio
                hand_flags.append(has_hand)

                # Bounding span & vertical entry (front/tabletop POV)
                if skin_px >= 20:
                    ys, xs = np.nonzero(skin)
                    span_w = float(xs.max() - xs.min()) / 160.0
                    span_h = float(ys.max() - ys.min()) / 90.0
                    hand_span_ratios.append(max(span_w, span_h))

                    # Front / egocentric tabletop POV:
                    # Hands enter from the lower / side-lower workspace rather than
                    # hanging exclusively from the top edge (upside-down 3rd person).
                    bottom_mass = float(np.mean(ys >= 30))  # lower 2/3 of frame
                    top_border_touch = float(np.mean(ys <= 4))
                    bottom_or_side_touch = float(np.mean((ys >= 78) | (xs <= 6) | (xs >= 153)))
                    is_front = (bottom_mass >= 0.45) and not (top_border_touch > 0.15 and bottom_or_side_touch < 0.05)
                    front_view_flags.append(is_front)

                    # 3. Manipulated object presence: non-skin structured edges near hands
                    y0 = max(0, int(ys.min()) - 12)
                    y1 = min(90, int(ys.max()) + 12)
                    x0 = max(0, int(xs.min()) - 14)
                    x1 = min(160, int(xs.max()) + 14)
                    roi_gray = gray[y0:y1, x0:x1]
                    roi_skin = skin[y0:y1, x0:x1]
                    edges = cv2.Canny(roi_gray, 50, 140)
                    non_skin_mask = (roi_skin == 0)
                    non_skin_area = max(1, int(np.count_nonzero(non_skin_mask)))
                    obj_edges = int(np.count_nonzero((edges > 0) & non_skin_mask))
                    object_edge_densities.append(obj_edges / float(non_skin_area))
                else:
                    # Fallback edge density in central workspace
                    center_edges = cv2.Canny(gray[15:75, 25:135], 50, 140)
                    object_edge_densities.append(float(np.count_nonzero(center_edges)) / (60.0 * 110.0))

            frame_idx += 1

        cap.release()

        if sampled == 0:
            empty_check = ValidationCheck(
                key="continuous_shot",
                label="Continuous Shot",
                passed=False,
                value="0 frames",
                threshold=">= 1.5s, 0 cuts",
                detail="Unreadable or empty video stream",
            )
            return InputValidationReport(
                status="REJECTED",
                passed=False,
                score=0.0,
                checks=[empty_check],
                rejection_reasons=["empty_or_unreadable_video"],
                metrics={"sampled_frames": 0},
            )

        hand_presence_ratio = float(np.mean(hand_flags)) if hand_flags else 0.0
        median_skin_ratio = float(np.median(skin_ratios)) if skin_ratios else 0.0
        median_span_ratio = float(np.median(hand_span_ratios)) if hand_span_ratios else 0.0
        mean_obj_edges = float(np.mean(object_edge_densities)) if object_edge_densities else 0.0
        mean_motion = float(np.mean(motion_energies)) if motion_energies else 0.0
        front_view_ratio = float(np.mean(front_view_flags)) if front_view_flags else 0.0

        # Gate 1: Continuous Shot (0 cuts + valid duration)
        shot_ok = (cut_count == 0) and (duration_sec >= self.min_duration_sec)
        chk_shot = ValidationCheck(
            key="continuous_shot",
            label="Continuous Shot",
            passed=shot_ok,
            value=f"{cut_count} cuts · {duration_sec:.1f}s",
            threshold=f"0 cuts, >= {self.min_duration_sec:.1f}s",
            detail=f"Min HSV correlation={min_hist_corr:.2f}",
        )

        # Gate 2: Hands Present
        hands_ok = hand_presence_ratio >= self.min_hand_presence_ratio
        chk_hands = ValidationCheck(
            key="hands_present",
            label="Hands Present",
            passed=hands_ok,
            value=f"{hand_presence_ratio * 100:.0f}% frames",
            threshold=f">= {self.min_hand_presence_ratio * 100:.0f}%",
            detail=f"Median skin area={median_skin_ratio * 100:.1f}%",
        )

        # Gate 3: Manipulated Object Present (structured non-skin workpiece + active motion)
        obj_ok = (mean_obj_edges >= self.min_object_edge_density) and (mean_motion >= self.min_motion_energy)
        chk_obj = ValidationCheck(
            key="object_manipulated",
            label="Object Manipulated",
            passed=obj_ok,
            value=f"edges {mean_obj_edges * 100:.1f}% · Δ{mean_motion:.1f}",
            threshold=f"edges >= {self.min_object_edge_density * 100:.1f}%, Δ >= {self.min_motion_energy:.1f}",
            detail="Non-skin object structure & manipulation motion in hand zone",
        )

        # Gate 4: Hand Framing / Distance (not too far, not too close)
        too_far = median_skin_ratio < self.min_skin_area_ratio or (hand_span_ratios and median_span_ratio < 0.08)
        too_close = median_skin_ratio > self.max_skin_area_ratio
        framing_ok = (not too_far) and (not too_close)
        framing_label = "Optimal" if framing_ok else ("Too Far" if too_far else "Too Close")
        chk_framing = ValidationCheck(
            key="hand_scale_framing",
            label="Hand Framing",
            passed=framing_ok,
            value=f"{framing_label} ({median_skin_ratio * 100:.1f}%)",
            threshold=f"{self.min_skin_area_ratio * 100:.1f}%–{self.max_skin_area_ratio * 100:.0f}% area",
            detail=f"Hand span={median_span_ratio * 100:.0f}% of frame",
        )

        # Gate 5: Front / Tabletop Viewpoint
        front_ok = bool(front_view_flags) and (front_view_ratio >= self.min_front_view_ratio)
        chk_front = ValidationCheck(
            key="front_view_pov",
            label="Front / POV View",
            passed=front_ok,
            value=f"{front_view_ratio * 100:.0f}% front",
            threshold=f">= {self.min_front_view_ratio * 100:.0f}%",
            detail="Tabletop / egocentric lower-lateral hand entry",
        )

        checks = [chk_shot, chk_hands, chk_obj, chk_framing, chk_front]
        rejection_reasons = [f"{c.key}({c.value})" for c in checks if not c.passed]
        passed_all = len(rejection_reasons) == 0
        score = sum(1.0 for c in checks if c.passed) / float(len(checks))

        return InputValidationReport(
            status="PASSED" if passed_all else "REJECTED",
            passed=passed_all,
            score=score,
            checks=checks,
            rejection_reasons=rejection_reasons,
            metrics={
                "sampled_frames": sampled,
                "duration_sec": round(duration_sec, 2),
                "fps": round(fps, 2),
                "cut_count": cut_count,
                "min_hist_corr": round(min_hist_corr, 3),
                "hand_presence_ratio": round(hand_presence_ratio, 3),
                "median_skin_ratio": round(median_skin_ratio, 4),
                "median_hand_span_ratio": round(median_span_ratio, 3),
                "object_edge_density": round(mean_obj_edges, 4),
                "mean_motion_energy": round(mean_motion, 2),
                "front_view_ratio": round(front_view_ratio, 3),
            },
        )
