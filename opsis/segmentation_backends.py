"""
SOTA Foreground Segmentation & Semantic Hand Masking (`opsis/segmentation_backends.py`).

Replaces fragile HSV/YCrCb skin thresholding and coarse background subtraction with
a clean cascading SOTA stack:
1. Foreground Object Cutout (`refine_object_cutout_rgba`):
   - `birefnet` / `rmbg2` (`ZhengPeng7/BiRefNet` or `briaai/RMBG-2.0` on CUDA GPU)
   - `rembg` (U2Net/ISNet fallback)
   - `grabcut_alpha` (deterministic OpenCV fallback, zero downloads)
2. Semantic Hand Exclusion Mask (`compute_semantic_hand_mask`):
   - When `has_hands=False`: returns an all-zero mask (NEVER subtracts wood,
     cardboard, brass, or gold objects!).
   - When `has_hands=True`:
     * Uses provided 21-keypoint 2D hand landmarks (`rh_2d`, `lh_2d`) to rasterize
       dilated convex hulls + finger skeletons.
     * Optionally invokes MediaPipe Hands when no pre-computed landmarks exist.
     * Falls back to YCrCb+HSV skin mask only if neither landmarks nor MediaPipe
       are available.
"""

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

_BIREFNET_MODEL = None
_BIREFNET_FAILED = False
_MP_HANDS = None
_MP_HANDS_FAILED = False

# Standard 21-keypoint hand skeleton bone pairs for finger mask rasterization
_HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


def _rasterize_landmarks_mask(
    img_h: int,
    img_w: int,
    hand_2d_list: Sequence[Optional[Sequence[Sequence[float]]]],
    thickness_ratio: float = 0.025,
) -> np.ndarray:
    """Draws dilated palm convex hull + finger bones for 21-pt normalized hand landmarks."""
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    thick = max(4, int(round(min(img_h, img_w) * thickness_ratio)))
    for hand in hand_2d_list:
        if not hand or len(hand) < 21:
            continue
        pts = []
        valid_map = {}
        for idx, p in enumerate(hand[:21]):
            if p and len(p) >= 2 and 0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0:
                px = int(round(float(p[0]) * (img_w - 1)))
                py = int(round(float(p[1]) * (img_h - 1)))
                pts.append([px, py])
                valid_map[idx] = (px, py)
        if len(pts) < 5:
            continue
        # Palm polygon (wrist + MCP knuckles)
        palm_pts = [valid_map[k] for k in (0, 1, 5, 9, 13, 17) if k in valid_map]
        if len(palm_pts) >= 3:
            hull = cv2.convexHull(np.array(palm_pts, dtype=np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
        for a, b in _HAND_BONES:
            if a in valid_map and b in valid_map:
                cv2.line(mask, valid_map[a], valid_map[b], 255, thickness=thick)
    if np.any(mask > 0):
        k = max(3, thick // 2)
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8), iterations=1)
    return mask


def _try_mediapipe_hand_mask(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Optional MediaPipe Hands semantic hand mask (avoids eating wooden/brass objects)."""
    global _MP_HANDS, _MP_HANDS_FAILED
    if _MP_HANDS_FAILED:
        return None
    try:
        if _MP_HANDS is None:
            import mediapipe as mp
            _MP_HANDS = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=0.45,
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = _MP_HANDS.process(rgb)
        h, w = bgr.shape[:2]
        if not res.multi_hand_landmarks:
            return np.zeros((h, w), dtype=np.uint8)
        hands_2d = []
        for hlm in res.multi_hand_landmarks:
            hands_2d.append([[lm.x, lm.y] for lm in hlm.landmark])
        return _rasterize_landmarks_mask(h, w, hands_2d)
    except Exception:
        _MP_HANDS_FAILED = True
        return None


def _skin_color_fallback_mask(bgr: np.ndarray) -> np.ndarray:
    """Dual YCrCb + HSV skin-color fallback mask."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m_ycrcb = cv2.inRange(ycrcb, np.array([40, 135, 82]), np.array([255, 178, 128]))
    m_hsv = cv2.inRange(hsv, np.array([0, 22, 42]), np.array([24, 220, 255]))
    skin = cv2.bitwise_and(m_ycrcb, m_hsv)
    kernel = np.ones((5, 5), np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
    return cv2.dilate(skin, kernel, iterations=1)


def compute_semantic_hand_mask(
    bgr: np.ndarray,
    has_hands: bool = True,
    rh_2d: Optional[Sequence[Sequence[float]]] = None,
    lh_2d: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[np.ndarray, str]:
    """
    Computes a binary hand exclusion mask (`255` = hand pixel, `0` = non-hand).
    Returns `(mask_uint8, backend_name)`.
    """
    h, w = bgr.shape[:2]
    if not has_hands:
        return np.zeros((h, w), dtype=np.uint8), "disabled_no_hands"

    # 1. Pre-computed 2D hand landmarks (most accurate, zero overhead)
    lm_mask = _rasterize_landmarks_mask(h, w, [rh_2d, lh_2d])
    if np.any(lm_mask > 0):
        return lm_mask, "hand_landmarks_hull"

    # 2. MediaPipe Hands semantic detector (never eats cardboard/brass/wood)
    mp_mask = _try_mediapipe_hand_mask(bgr)
    if mp_mask is not None:
        return mp_mask, "mediapipe_hands"

    # 3. Skin-color fallback
    return _skin_color_fallback_mask(bgr), "skin_ycrcb_hsv_fallback"


def _try_birefnet_gpu(rgb: np.ndarray) -> Optional[np.ndarray]:
    """SOTA Brick: BiRefNet / RMBG-2.0 crisp foreground alpha matting on CUDA GPU."""
    global _BIREFNET_MODEL, _BIREFNET_FAILED
    if _BIREFNET_FAILED:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            _BIREFNET_FAILED = True
            return None
        from PIL import Image
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        if _BIREFNET_MODEL is None:
            for model_id in ("ZhengPeng7/BiRefNet", "briaai/RMBG-2.0"):
                try:
                    _BIREFNET_MODEL = AutoModelForImageSegmentation.from_pretrained(
                        model_id, trust_remote_code=True
                    ).to("cuda").eval()
                    print(f"  [Seg:{model_id}] Loaded on CUDA GPU", flush=True)
                    break
                except Exception:
                    continue
            if _BIREFNET_MODEL is None:
                _BIREFNET_FAILED = True
                return None

        h, w = rgb.shape[:2]
        tf = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        inp = tf(Image.fromarray(rgb)).unsqueeze(0).to("cuda")
        with torch.no_grad():
            preds = _BIREFNET_MODEL(inp)[-1].sigmoid().cpu()
        alpha = (preds[0].squeeze().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    except Exception:
        _BIREFNET_FAILED = True
        return None


def unload_segmentation_models() -> None:
    """Releases cached GPU segmentation models (BiRefNet/RMBG-2.0) to prevent Colab OOM."""
    global _BIREFNET_MODEL
    if _BIREFNET_MODEL is not None:
        del _BIREFNET_MODEL
        _BIREFNET_MODEL = None
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def refine_object_cutout_rgba(
    crop_rgba: np.ndarray,
    use_gpu: bool = False,
) -> Tuple[np.ndarray, str]:
    """
    Refines an object RGBA crop's alpha channel using the best available matting brick:
      1. BiRefNet / RMBG-2.0 (CUDA GPU)
      2. rembg (if installed)
      3. Existing alpha channel (passthrough fallback)
    """
    if crop_rgba is None or crop_rgba.ndim != 3 or crop_rgba.shape[0] < 16 or crop_rgba.shape[1] < 16:
        return crop_rgba, "passthrough"

    rgb = crop_rgba[:, :, :3]
    base_alpha = crop_rgba[:, :, 3] if crop_rgba.shape[2] == 4 else np.full(rgb.shape[:2], 255, dtype=np.uint8)

    if use_gpu:
        bi_alpha = _try_birefnet_gpu(rgb)
        if bi_alpha is not None and int(np.count_nonzero(bi_alpha > 127)) >= 32:
            # Intersect with existing hand-excluded alpha so hands stay masked out
            combined = np.minimum(bi_alpha, base_alpha)
            return np.dstack([rgb, combined]), "birefnet_rmbg2"

    try:
        from PIL import Image
        from rembg import remove

        out_pil = remove(Image.fromarray(rgb))
        rem_alpha = np.asarray(out_pil.convert("RGBA"))[:, :, 3]
        if int(np.count_nonzero(rem_alpha > 127)) >= 32:
            combined = np.minimum(rem_alpha, base_alpha)
            return np.dstack([rgb, combined]), "rembg"
    except Exception:
        pass

    return np.dstack([rgb, base_alpha]), "passthrough"
