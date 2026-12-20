"""
Visual Object Identification & Web Physical Grounding (`src/dynamics/visual_object_identifier.py`).

Extracts the sharpest object keyframe from a demonstration video and identifies
the exact real-world brand/model via pluggable Google Lens-style visual search
providers:
1. Google Cloud Vision `WEB_DETECTION` (`GOOGLE_VISION_API_KEY`) — Google Lens
   web-entity & best-guess label matching directly on raw image bytes.
2. Gemini Multimodal Vision (`GEMINI_API_KEY`) — direct visual product
   identification + structured physical specification extraction (mass, dims, material).
3. SerpApi Google Lens (`SERPAPI_API_KEY`, when `image_url` is available) — full
   Google Lens visual_matches & knowledge_graph lookup.
4. Deterministic Offline/Catalog Fallback — resolves against `PhysicalSpecResolver`
   verified manufacturer & YCB catalogs when no external API key is configured.

The resolved product label is cross-checked with `PhysicalSpecResolver` to supply
robot-ready dynamics priors (exact mass in grams, 3D dimensions in mm, material
density, Coulomb friction, and minimum required grip force in Newtons).
"""

import base64
from dataclasses import dataclass, field
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

from opsis.web_physical_grounding import PhysicalObjectSpec, PhysicalSpecResolver


def _load_local_dotenv() -> None:
    """
    Lightweight, zero-dependency `.env` loader for the repository root.
    Loads KEY=VALUE pairs into `os.environ` only if not already set in the shell.
    Never logs or echoes secret values.
    """
    candidates = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env")),
        os.path.abspath(os.path.join(os.getcwd(), ".env")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env")),
    ]
    env_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not env_path:
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val and key not in os.environ:
                    os.environ[key] = val
    except Exception:
        pass


def build_multiview_contact_sheet(
    crops_rgba: List[np.ndarray],
    tile_size: int = 320,
    max_views: int = 4,
) -> Optional[bytes]:
    """
    Composites up to `max_views` harvested RGBA object crops into a crisp 2x2
    white-background JPEG contact sheet so VLM models (Gemini Vision / Google Vision)
    observe front, side, and back angles in a single multimodal call.
    """
    valid = [
        c for c in (crops_rgba or [])
        if c is not None and getattr(c, "ndim", 0) == 3 and c.shape[0] >= 12 and c.shape[1] >= 12
    ][:max_views]
    if not valid:
        return None

    cols = 2 if len(valid) > 1 else 1
    rows = 2 if len(valid) > 2 else 1
    canvas = np.full((rows * tile_size, cols * tile_size, 3), 248, dtype=np.uint8)

    for idx, crop in enumerate(valid):
        r, c = idx // cols, idx % cols
        rgb = crop[:, :, :3].astype(np.float32)
        if crop.shape[2] == 4:
            alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
            rgb = rgb * alpha + 248.0 * (1.0 - alpha)
        bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        h_c, w_c = bgr.shape[:2]
        scale = min((tile_size - 16) / max(w_c, 1), (tile_size - 16) / max(h_c, 1))
        nw, nh = max(1, int(round(w_c * scale))), max(1, int(round(h_c * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        y0 = r * tile_size + (tile_size - nh) // 2
        x0 = c * tile_size + (tile_size - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return bytes(buf) if ok else None


@dataclass
class VisualObjectMatch:
    """Result of visual object recognition on a video keyframe."""

    identified_name: str
    provider: str  # google_vision_web_detection | gemini_vision | serpapi_google_lens | catalog_fallback
    confidence: float
    candidates: List[str] = field(default_factory=list)
    estimated_mass_g: Optional[float] = None
    estimated_dims_mm: Optional[Tuple[float, float, float]] = None
    estimated_material: Optional[str] = None
    keyframe_index: int = 0
    role: str = "workpiece"  # workpiece | tool | container | secondary

    def to_dict(self) -> Dict:
        return {
            "identified_name": self.identified_name,
            "role": self.role,
            "provider": self.provider,
            "confidence": round(float(self.confidence), 3),
            "candidates": list(self.candidates[:5]),
            "estimated_mass_g": self.estimated_mass_g,
            "estimated_dims_mm": list(self.estimated_dims_mm) if self.estimated_dims_mm else None,
            "estimated_material": self.estimated_material,
            "keyframe_index": int(self.keyframe_index),
        }


class VisualObjectIdentifier:
    """
    Google Lens-style visual object recognizer paired with web physical grounding.
    Supports multi-object scenes (primary workpiece + secondary tools / containers).
    """

    def __init__(
        self,
        google_vision_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        serpapi_api_key: Optional[str] = None,
        timeout_sec: float = 8.0,
    ):
        _load_local_dotenv()
        self.google_vision_api_key = (
            google_vision_api_key
            if google_vision_api_key is not None
            else os.environ.get("GOOGLE_VISION_API_KEY", "").strip()
        )
        self.gemini_api_key = (
            gemini_api_key
            if gemini_api_key is not None
            else os.environ.get("GEMINI_API_KEY", "").strip()
        )
        self.serpapi_api_key = (
            serpapi_api_key
            if serpapi_api_key is not None
            else os.environ.get("SERPAPI_API_KEY", "").strip()
        )
        self.timeout_sec = timeout_sec

    @staticmethod
    def extract_best_object_keyframe(
        video_path: str,
        num_samples: int = 10,
        out_jpg_path: Optional[str] = None,
    ) -> Tuple[bytes, int]:
        """
        Samples frames across `video_path`, selects the sharpest frame (highest
        Laplacian variance in the central manipulation zone), and returns JPEG bytes
        plus the selected frame index.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        indices = np.linspace(
            int(total_frames * 0.15),
            max(int(total_frames * 0.85), 0),
            num=max(1, min(num_samples, total_frames)),
            dtype=int,
        )

        best_score = -1.0
        best_frame = None
        best_idx = 0

        for idx in sorted(set(int(i) for i in indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            roi = frame[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness > best_score:
                best_score = sharpness
                best_frame = frame
                best_idx = idx

        cap.release()
        if best_frame is None:
            raise ValueError(f"No readable frames in video: {video_path}")

        # Resize to max 768px width for fast, crisp visual search upload
        h, w = best_frame.shape[:2]
        if w > 768:
            scale = 768.0 / float(w)
            best_frame = cv2.resize(best_frame, (768, int(round(h * scale))))

        ok, buf = cv2.imencode(".jpg", best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("Failed to encode keyframe JPEG")
        jpg_bytes = buf.tobytes()

        if out_jpg_path:
            os.makedirs(os.path.dirname(os.path.abspath(out_jpg_path)), exist_ok=True)
            with open(out_jpg_path, "wb") as f:
                f.write(jpg_bytes)

        return jpg_bytes, best_idx

    @staticmethod
    def extract_contact_object_snapshots(
        video_path: str,
        rh_2d: Optional[List] = None,
        lh_2d: Optional[List] = None,
        interval_sec: float = 2.0,
        max_snapshots: int = 8,
    ) -> List[Dict]:
        """
        Periodically samples frames across `video_path` and extracts cropped JPEG snapshots
        ONLY around active hand-object contact zones (ignoring untouched table clutter).
        Supports sequential or parallel multi-object manipulation (e.g. LH holding a jar/padlock
        while RH manipulates a spoon/key).
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, int(round(fps * interval_sec)))
        if total_frames // step > max_snapshots:
            step = max(1, total_frames // max_snapshots)

        snapshots: List[Dict] = []
        for idx in range(0, total_frames, step):
            if len(snapshots) >= max_snapshots:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]

            # Identify active hand grasp pockets (RH and LH separately)
            pockets: List[Tuple[str, int, int]] = []
            for hand_label, track in (("RH", rh_2d), ("LH", lh_2d)):
                if track and idx < len(track):
                    pts = track[idx]
                    if pts and len(pts) == 21 and pts[0][0] >= 0.0 and pts[4][0] >= 0.0 and pts[8][0] >= 0.0:
                        px = int(round(0.5 * (float(pts[4][0]) + float(pts[8][0])) * w))
                        py = int(round(0.5 * (float(pts[4][1]) + float(pts[8][1])) * h))
                        pockets.append((hand_label, px, py))

            # Fallback to central manipulation ROI if 2D hand tracks are not provided yet
            if not pockets:
                pockets.append(("CENTER", w // 2, h // 2))

            crop_r = int(min(w, h) * 0.28)
            for hand_label, cx_p, cy_p in pockets:
                x0, x1 = max(0, cx_p - crop_r), min(w, cx_p + crop_r)
                y0, y1 = max(0, cy_p - crop_r), min(h, cy_p + crop_r)
                roi = frame[y0:y1, x0:x1]
                if roi.size == 0:
                    continue
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                edge_density = float(np.count_nonzero(cv2.Canny(gray, 50, 140))) / float(max(gray.size, 1))
                # Only keep snapshots with structured object edges in the hand contact zone
                if edge_density < 0.015:
                    continue
                ok_enc, buf = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok_enc:
                    snapshots.append({
                        "frame_idx": idx,
                        "time_sec": round(idx / fps, 2),
                        "hand": hand_label,
                        "edge_density": round(edge_density, 4),
                        "jpeg_bytes": buf.tobytes(),
                    })
        cap.release()
        return snapshots

    def _query_google_vision_web_detection(self, jpg_bytes: bytes, frame_idx: int) -> Optional[VisualObjectMatch]:
        """Calls Google Cloud Vision WEB_DETECTION (Google Lens web entity engine)."""
        if not self.google_vision_api_key:
            return None
        try:
            url = (
                "https://vision.googleapis.com/v1/images:annotate?key="
                + urllib.parse.quote(self.google_vision_api_key)
            )
            payload = {
                "requests": [
                    {
                        "image": {"content": base64.b64encode(jpg_bytes).decode("ascii")},
                        "features": [{"type": "WEB_DETECTION", "maxResults": 8}],
                    }
                ]
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))

            web_det = (data.get("responses") or [{}])[0].get("webDetection") or {}
            best_guesses = [g.get("label", "").strip() for g in web_det.get("bestGuessLabels", []) if g.get("label")]
            entities = [
                (e.get("description", "").strip(), float(e.get("score", 0.5)))
                for e in web_det.get("webEntities", [])
                if e.get("description")
            ]
            candidates = best_guesses + [e[0] for e in entities if e[0] not in best_guesses]
            if not candidates:
                return None

            top_label = candidates[0]
            top_conf = entities[0][1] if entities else 0.78
            return VisualObjectMatch(
                identified_name=top_label,
                provider="google_vision_web_detection",
                confidence=min(1.0, max(0.0, top_conf)),
                candidates=candidates[:5],
                keyframe_index=frame_idx,
            )
        except Exception:
            return None

    def _query_gemini_vision(self, jpg_bytes: bytes, frame_idx: int, context_hint: str = "") -> Optional[VisualObjectMatch]:
        """Calls Gemini multimodal vision to identify exact object brand/model & physical specs."""
        if not self.gemini_api_key:
            return None
        try:
            ctx_prefix = (
                f"Source video title / context: '{context_hint}'. Use this context when identifying the exact brand/model.\n"
                if (context_hint and not context_hint.startswith("yt_") and context_hint.lower() not in ("object", "unknown object"))
                else ""
            )
            prompt = (
                f"{ctx_prefix}"
                "Identify the primary rigid physical object shown in this image. "
                "Return ONLY valid JSON with keys: "
                "product_name (exact brand and model if recognizable, else concise object name), "
                "candidates (list of up to 3 plausible product names), "
                "mass_g (realistic real-world weight in grams as a number), "
                "dims_mm (list of 3 numbers [width, depth, height] in millimeters), "
                "material (short material string), "
                "confidence (0.0 to 1.0)."
            )
            env_model = os.environ.get("GEMINI_MODEL", "").strip()
            model_candidates = [
                m for m in (
                    env_model,
                    "gemini-3.5-flash-lite",
                    "gemini-flash-lite-latest",
                    "gemini-3.5-flash",
                    "gemini-flash-latest",
                )
                if m
            ]
            img_b64 = base64.b64encode(jpg_bytes).decode("ascii")
            data = None
            last_err: Optional[Exception] = None
            for model_name in model_candidates:
                gen_cfg: Dict = {"responseMimeType": "application/json", "temperature": 0.1}
                if "2.5" in model_name:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                payload_bytes = json.dumps({
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                            ]
                        }
                    ],
                    "generationConfig": gen_cfg,
                }).encode("utf-8")
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model_name}:generateContent?key="
                    + urllib.parse.quote(self.gemini_api_key)
                )
                req = urllib.request.Request(
                    url,
                    data=payload_bytes,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=max(self.timeout_sec, 25.0)) as resp:
                        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    break
                except Exception as req_err:
                    last_err = req_err
                    continue
            if data is None:
                raise last_err or RuntimeError("All Gemini model endpoints failed")

            text = (
                (data.get("candidates") or [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            parsed = json.loads(m.group(0) if m else text)
            name = str(parsed.get("product_name", "")).strip()
            if not name:
                return None

            mass_g = parsed.get("mass_g")
            mass_val = float(mass_g) if isinstance(mass_g, (int, float)) and 5.0 <= mass_g <= 15000.0 else None

            dims = parsed.get("dims_mm")
            dims_val = None
            if isinstance(dims, list) and len(dims) == 3 and all(isinstance(v, (int, float)) for v in dims):
                d_t = tuple(round(float(v), 1) for v in dims)
                if all(10.0 <= v <= 600.0 for v in d_t):
                    dims_val = d_t

            cands = parsed.get("candidates") or [name]
            return VisualObjectMatch(
                identified_name=name,
                provider="gemini_vision",
                confidence=float(np.clip(float(parsed.get("confidence", 0.8)), 0.0, 1.0)),
                candidates=[str(c) for c in cands[:5]],
                estimated_mass_g=mass_val,
                estimated_dims_mm=dims_val,
                estimated_material=str(parsed.get("material", "")).strip() or None,
                keyframe_index=frame_idx,
            )
        except Exception as e:
            err_msg = re.sub(r"key=[^&\s]+", "key=***", str(e))
            print(f"  [!] Gemini Vision failed ({type(e).__name__}: {err_msg[:160]})", flush=True)
            return None

    def _query_serpapi_google_lens(self, image_url: str, frame_idx: int) -> Optional[VisualObjectMatch]:
        """Calls SerpApi Google Lens endpoint when a reachable image URL is provided."""
        if not self.serpapi_api_key or not image_url:
            return None
        try:
            params = urllib.parse.urlencode({
                "engine": "google_lens",
                "url": image_url,
                "api_key": self.serpapi_api_key,
            })
            url = f"https://serpapi.com/search.json?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "PraxisVisualGrounding/1.0"})
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))

            candidates: List[str] = []
            for kg in data.get("knowledge_graph", []):
                if kg.get("title"):
                    candidates.append(str(kg["title"]).strip())
            for vm in data.get("visual_matches", [])[:5]:
                if vm.get("title"):
                    t = str(vm["title"]).strip()
                    if t not in candidates:
                        candidates.append(t)

            if not candidates:
                return None

            return VisualObjectMatch(
                identified_name=candidates[0],
                provider="serpapi_google_lens",
                confidence=0.85,
                candidates=candidates[:5],
                keyframe_index=frame_idx,
            )
        except Exception:
            return None

    def identify_from_video(
        self,
        video_path: str,
        hint_label: str = "",
        image_url: str = "",
        out_keyframe_path: Optional[str] = None,
    ) -> VisualObjectMatch:
        """
        Runs the visual object recognition cascade on `video_path`.
        Always returns a valid `VisualObjectMatch` (falling back to catalog/hint
        when no external vision API key is configured).
        """
        jpg_bytes, frame_idx = self.extract_best_object_keyframe(
            video_path, out_jpg_path=out_keyframe_path
        )

        # 1. Google Cloud Vision Web Detection (Google Lens entity engine)
        match = self._query_google_vision_web_detection(jpg_bytes, frame_idx)
        if match:
            return match

        # 2. SerpApi Google Lens (if public image_url + key provided)
        if image_url:
            match = self._query_serpapi_google_lens(image_url, frame_idx)
            if match:
                return match

        # 3. Gemini Multimodal Vision
        match = self._query_gemini_vision(jpg_bytes, frame_idx)
        if match:
            return match

        # 4. Deterministic offline fallback using hint / filename
        fallback_name = (hint_label or os.path.splitext(os.path.basename(video_path))[0]).strip()
        return VisualObjectMatch(
            identified_name=fallback_name or "Rigid Tabletop Workpiece",
            provider="catalog_fallback",
            confidence=0.65 if hint_label else 0.40,
            candidates=[fallback_name] if fallback_name else [],
            keyframe_index=frame_idx,
        )

    def _ground_single(
        self,
        match: VisualObjectMatch,
        resolver: PhysicalSpecResolver,
        visual_dims_mm: Optional[List[float]] = None,
    ) -> Dict:
        """Resolves verified physical specs for one visually identified object."""
        dims_hint = list(match.estimated_dims_mm) if match.estimated_dims_mm else visual_dims_mm
        spec: PhysicalObjectSpec = resolver.resolve(match.identified_name, visual_dims_mm=dims_hint)

        final_mass_g = spec.mass_g
        final_source = spec.source
        if (
            match.estimated_mass_g is not None
            and spec.source == "volumetric_density_estimate"
        ):
            final_mass_g = round(float(match.estimated_mass_g), 1)
            final_source = f"visual_id:{match.provider}"

        min_grip_n = round(final_mass_g * 0.00981 / max(spec.friction_coeff, 0.15) * 1.5, 2)
        spec_dict = spec.to_dict()
        spec_dict["mass_g"] = final_mass_g
        spec_dict["source"] = final_source
        spec_dict["min_grip_force_n"] = min_grip_n
        return {
            "role": match.role,
            "visual_match": match.to_dict(),
            "physical_spec": spec_dict,
        }

    def identify_and_ground(
        self,
        video_path: str,
        hint_label: str = "",
        secondary_hints: Optional[List[str]] = None,
        visual_dims_mm: Optional[List[float]] = None,
        allow_web_lookup: bool = True,
        image_url: str = "",
        out_keyframe_path: Optional[str] = None,
    ) -> Dict:
        """
        Full Stage-0 Multi-Object Identification + Web Physical Grounding:
        1. Visually identifies the primary object (and secondary tools/containers when present).
        2. Resolves verified real-world weight (g), dimensions (mm), material, density, and grip force
           for every detected object in the scene.
        """
        match = self.identify_from_video(
            video_path=video_path,
            hint_label=hint_label,
            image_url=image_url,
            out_keyframe_path=out_keyframe_path,
        )

        resolver = PhysicalSpecResolver(allow_web_lookup=allow_web_lookup)
        primary_entry = self._ground_single(match, resolver, visual_dims_mm=visual_dims_mm)
        objects_list: List[Dict] = [primary_entry]

        # Ground any secondary objects/tools explicitly known for the scene (e.g. hand tool, container)
        seen_names = {primary_entry["physical_spec"]["name"].lower(), match.identified_name.lower()}
        for sec in (secondary_hints or []):
            sec_clean = (sec or "").strip()
            if not sec_clean or sec_clean.lower() in ("none", "unknown", "n/a") or sec_clean.lower() in seen_names:
                continue
            seen_names.add(sec_clean.lower())
            sec_match = VisualObjectMatch(
                identified_name=sec_clean,
                provider=match.provider,
                confidence=max(0.5, match.confidence - 0.1),
                candidates=[sec_clean],
                keyframe_index=match.keyframe_index,
                role="tool",
            )
            objects_list.append(self._ground_single(sec_match, resolver))

        return {
            "visual_match": primary_entry["visual_match"],
            "physical_spec": primary_entry["physical_spec"],
            "objects": objects_list,
            "configured_providers": {
                "google_vision_web_detection": bool(self.google_vision_api_key),
                "serpapi_google_lens": bool(self.serpapi_api_key),
                "gemini_vision": bool(self.gemini_api_key),
            },
        }

    def identify_from_multiview_crops(
        self,
        crops_rgba: List[np.ndarray],
        hint_label: str = "",
        allow_web_lookup: bool = True,
    ) -> Optional[Dict]:
        """
        Identifies an object from a 2x2 multi-angle contact sheet of its harvested
        RGBA crops so VLM providers see both brand/logo faces and side thickness in
        a single call. Returns `None` if no live provider succeeds (caller falls back
        to `identify_and_ground`).
        """
        sheet_jpeg = build_multiview_contact_sheet(crops_rgba, tile_size=320, max_views=4)
        if not sheet_jpeg:
            return None

        match = (
            self._query_gemini_vision(sheet_jpeg, frame_idx=0, context_hint=hint_label)
            or self._query_google_vision_web_detection(sheet_jpeg, frame_idx=0)
        )
        if match is None:
            return None
        match.provider = f"{match.provider}_multiview"
        resolver = PhysicalSpecResolver(allow_web_lookup=allow_web_lookup)
        primary_entry = self._ground_single(match, resolver)
        return {
            "visual_match": primary_entry["visual_match"],
            "physical_spec": primary_entry["physical_spec"],
            "objects": [primary_entry],
            "multiview_contact_sheet": True,
        }

    def discover_scene_objects_gemini_vision(
        self,
        video_path: str,
        video_title_context: str = "",
        num_keyframes: int = 0,
        sample_fps: float = 1.0,
        max_frames: int = 40,
    ) -> List[Dict]:
        """
        Gemini-First Full-Video 1-FPS Grounded Object Discovery (1 API call per clip):
        Samples the ENTIRE video at `sample_fps` (default 1 frame per second, up to
        `max_frames`) and sends ALL frames chronologically in ONE single multimodal
        Gemini Vision request (with `video_title_context` and HTTP 429/503 backoff).

        Gemini returns:
          - Every distinct physical object in the video (`name`, `dims_mm`, `mass_g`, `role`),
          - Exact per-second `box_2d` `[ymin, xmin, ymax, xmax]` ONLY on the seconds
            where each object is actually visible (yielding true presence `[frame_in, frame_out]`
            intervals and clean, cut-aware `(X, Y)` trajectories).
        """
        if not self.gemini_api_key or not os.path.isfile(video_path):
            return []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        dur_sec = total_frames / max(fps, 1.0)
        if num_keyframes and num_keyframes > 0:
            n_kf = max(1, min(max_frames, int(num_keyframes)))
        else:
            n_kf = max(2, min(max_frames, int(round(dur_sec * sample_fps)) + 1))
        step_f = max(1, int(round((total_frames - 1) / max(1, n_kf - 1)))) if n_kf > 1 else total_frames
        sample_indices = sorted({min(total_frames - 1, int(round(k * (total_frames - 1) / max(1, n_kf - 1)))) for k in range(n_kf)})

        frames_data: List[Tuple[int, np.ndarray, str]] = []
        cut_slots: set = set()
        prev_hist = None
        for slot, f_idx in enumerate(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            h, w = bgr.shape[:2]
            # Fast HSV histogram jump detector to flag hard scene cuts between consecutive seconds
            hsv_s = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv_s], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                if corr < 0.42:
                    cut_slots.add(slot)
            prev_hist = hist

            scale = min(1.0, 576.0 / max(w, 1))
            send_bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
            ok_enc, buf = cv2.imencode(".jpg", send_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok_enc:
                continue
            frames_data.append((f_idx, bgr, base64.b64encode(buf.tobytes()).decode("ascii")))
        cap.release()
        if not frames_data:
            return []

        ctx_line = f"Video title / context: '{video_title_context}'. Use this context when identifying exact brands and models.\n" if video_title_context else ""
        prompt = (
            f"{ctx_line}"
            f"You are given {len(frames_data)} chronological frames (frame_slot 0..{len(frames_data)-1}, ~1 fps) covering the ENTIRE video.\n"
            "Detect ALL distinct rigid physical objects visible across the video (do NOT include hands, fingers, wrists, arms, person, table/desk, towel, or background).\n"
            "CRITICAL RULES:\n"
            "1. Separate distinct physical objects even when adjacent or overlapping (e.g. a controller AND its packaging box = 2 separate objects; a pocket knife in front of its box = 2 separate objects; a lock AND a screwdriver/key = separate objects).\n"
            "2. For EACH object, list detections ONLY for the exact frame_slots where that object is actually visible in the image (do NOT include frame_slots where it is absent or after a scene cut where it disappears).\n"
            "3. Keep box_2d TIGHT around the object itself (excluding empty table/background).\n"
            "Return ONLY valid JSON with key 'objects': a list of up to 8 distinct objects, each with:\n"
            "- name: exact brand/model if recognizable, else concise descriptive name\n"
            "- dims_mm: [width_mm, depth_mm, height_mm] realistic real-world dimensions in millimeters\n"
            "- mass_g: realistic weight in grams\n"
            "- role: 'workpiece' | 'container' | 'tool' | 'accessory'\n"
            "- is_manipulated: boolean (true if held or actively manipulated in any frame)\n"
            "- detections: list of {frame_slot: int, box_2d: [ymin, xmin, ymax, xmax]} (integers scaled 0..1000)."
        )

        parts: List[Dict] = [{"text": prompt}]
        for slot, (f_idx, _bgr, jpg_b64) in enumerate(frames_data):
            parts.append({"text": f"slot={slot} (t={f_idx / max(fps, 1.0):.1f}s):"})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": jpg_b64}})

        env_model = os.environ.get("GEMINI_MODEL", "").strip()
        model_candidates = [
            m for m in (env_model, "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash", "gemini-flash-latest") if m
        ]
        bg_ban_terms = (
            "hand", "finger", "thumb", "wrist", "arm", "person", "human", "skin",
            "table", "desk", "mat", "towel", "cloth", "fabric", "background", "surface", "floor", "wall",
        )

        parsed_objs: List[Dict] = []
        used_model_name: str = ""
        last_err: Optional[Exception] = None
        for model_name in model_candidates:
            gen_cfg: Dict = {"responseMimeType": "application/json", "temperature": 0.1}
            if "2.5" in model_name:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            payload_bytes = json.dumps({
                "contents": [{"parts": parts}],
                "generationConfig": gen_cfg,
            }).encode("utf-8")
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key="
                + urllib.parse.quote(self.gemini_api_key)
            )
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, data=payload_bytes, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=max(self.timeout_sec, 65.0)) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    txt = (
                        (body.get("candidates") or [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                    )
                    m_json = re.search(r"(\{.*\}|\[.*\])", txt, flags=re.DOTALL)
                    parsed = json.loads(m_json.group(0) if m_json else txt)
                    parsed_objs = parsed.get("objects") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
                    if parsed_objs:
                        used_model_name = model_name
                        break
                except urllib.error.HTTPError as he:
                    last_err = he
                    if he.code in (429, 503) and attempt < 2:
                        wait_s = 6.0 * (attempt + 1)
                        print(f"  [Gemini-Grounded] HTTP {he.code} on {model_name}, retrying in {wait_s:.0f}s...", flush=True)
                        time.sleep(wait_s)
                        continue
                    break
                except Exception as req_err:
                    last_err = req_err
                    break
            if parsed_objs:
                break

        if not parsed_objs and last_err is not None:
            err_msg = re.sub(r"key=[^&\s]+", "key=***", str(last_err))
            print(f"  [!] Gemini Vision 1-fps discovery failed ({type(last_err).__name__}: {err_msg[:160]})", flush=True)
            return []

        grouped: Dict[str, Dict] = {}
        from opsis.scene_object_registry import _semantic_object_family

        for item in (parsed_objs or []):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            low_name = name.lower()
            if any(re.search(rf"\b{re.escape(bt)}\b", low_name) for bt in bg_ban_terms):
                continue

            dets = item.get("detections")
            if not isinstance(dets, list) or not dets:
                bb_single = item.get("box_2d")
                dets = [{"frame_slot": 0, "box_2d": bb_single}] if isinstance(bb_single, list) else []

            for det in dets:
                if not isinstance(det, dict):
                    continue
                slot = int(det.get("frame_slot", 0))
                if slot < 0 or slot >= len(frames_data):
                    continue
                bb_raw = det.get("box_2d")
                if not isinstance(bb_raw, list) or len(bb_raw) != 4:
                    continue
                f_idx, bgr, _ = frames_data[slot]
                h, w = bgr.shape[:2]
                ymin, xmin, ymax, xmax = [float(v) for v in bb_raw]
                x0 = max(0, min(w - 1, int(round(xmin / 1000.0 * w))))
                y0 = max(0, min(h - 1, int(round(ymin / 1000.0 * h))))
                x1 = max(x0 + 16, min(w, int(round(xmax / 1000.0 * w))))
                y1 = max(y0 + 16, min(h, int(round(ymax / 1000.0 * h))))
                bw, bh = (x1 - x0), (y1 - y0)
                if bw < 20 or bh < 20:
                    continue
                if (bw * bh) > 0.97 * float(w * h):
                    continue
                if bw >= 0.82 * w and y0 <= int(0.02 * h) and y1 <= int(0.68 * h):
                    continue

                crop_bgr = bgr[y0:y1, x0:x1]
                ok_c, cbuf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                crop_jpeg = cbuf.tobytes() if ok_c else b""
                area = bw * bh

                fam = _semantic_object_family(name)
                if fam not in grouped:
                    grouped[fam] = {
                        "label": name,
                        "role": str(item.get("role") or "workpiece"),
                        "is_manipulated": bool(item.get("is_manipulated", False)),
                        "estimated_dims_mm": item.get("dims_mm") if (isinstance(item.get("dims_mm"), list) and len(item.get("dims_mm")) == 3) else None,
                        "estimated_mass_g": float(item["mass_g"]) if isinstance(item.get("mass_g"), (int, float)) else None,
                        "frame_appear": f_idx,
                        "frame_disappear": f_idx,
                        "best_area": area,
                        "best_frame_idx": f_idx,
                        "best_bbox": [x0, y0, x1, y1],
                        "crop_jpeg": crop_jpeg,
                        "multi_angle_crops": [{"frame_idx": f_idx, "slot": slot, "crop_jpeg": crop_jpeg, "bbox": [x0, y0, x1, y1]}],
                        "confirmed_slots": {slot: (f_idx, [x0, y0, x1, y1])},
                        "detections_count": 1,
                        "provider": "gemini_vision_grounded",
                        "gemini_model": used_model_name or "gemini-3.5-flash-lite",
                    }
                else:
                    rec = grouped[fam]
                    rec["frame_appear"] = min(rec["frame_appear"], f_idx)
                    rec["frame_disappear"] = max(rec["frame_disappear"], f_idx)
                    rec["is_manipulated"] = bool(rec["is_manipulated"] or item.get("is_manipulated", False))
                    rec["detections_count"] += 1
                    rec["confirmed_slots"][slot] = (f_idx, [x0, y0, x1, y1])
                    rec["multi_angle_crops"].append({"frame_idx": f_idx, "slot": slot, "crop_jpeg": crop_jpeg, "bbox": [x0, y0, x1, y1]})
                    if area > rec["best_area"]:
                        rec["best_area"] = area
                        rec["best_frame_idx"] = f_idx
                        rec["best_bbox"] = [x0, y0, x1, y1]
                        rec["crop_jpeg"] = crop_jpeg
                        if len(name) > len(rec["label"]):
                            rec["label"] = name

        out = sorted(grouped.values(), key=lambda d: (not d["is_manipulated"], -d["detections_count"], -d["best_area"]))
        half_step = max(1, step_f // 2)
        for rec in out:
            c_slots = sorted(rec["confirmed_slots"].keys())
            # Build exact contiguous presence intervals, splitting on gaps (> 1 slot) or hard scene cuts!
            intervals = []
            if c_slots:
                seg_start = c_slots[0]
                seg_prev = c_slots[0]
                for s in c_slots[1:]:
                    if (s - seg_prev) > 1 or s in cut_slots:
                        f_in = max(0, rec["confirmed_slots"][seg_start][0] - half_step)
                        f_out = min(total_frames - 1, rec["confirmed_slots"][seg_prev][0] + half_step)
                        intervals.append({
                            "frame_in": f_in, "frame_out": f_out,
                            "t_in": round(f_in / max(fps, 1.0), 2), "t_out": round(f_out / max(fps, 1.0), 2),
                        })
                        seg_start = s
                    seg_prev = s
                f_in = max(0, rec["confirmed_slots"][seg_start][0] - half_step)
                f_out = min(total_frames - 1, rec["confirmed_slots"][seg_prev][0] + half_step)
                intervals.append({
                    "frame_in": f_in, "frame_out": f_out,
                    "t_in": round(f_in / max(fps, 1.0), 2), "t_out": round(f_out / max(fps, 1.0), 2),
                })
            rec["intervals"] = intervals
            if intervals:
                rec["frame_appear"] = intervals[0]["frame_in"]
                rec["frame_disappear"] = intervals[-1]["frame_out"]
            # Subsample up to 6 diverse Gemini-confirmed crops for 3D reconstruction & texture baking
            all_mc = rec["multi_angle_crops"]
            if len(all_mc) > 6:
                picks = [all_mc[int(round(k * (len(all_mc) - 1) / 5.0))] for k in range(6)]
                rec["multi_angle_crops"] = picks
            rec["cut_frames"] = sorted(frames_data[cs][0] for cs in cut_slots if cs < len(frames_data))

        if out:
            print(
                f"  [Gemini-1FPS] 1-call full-video ({len(frames_data)} frames, {len(cut_slots)} cut(s)) discovered {len(out)} object(s): "
                + ", ".join(f"{d['label']}[{d['detections_count']}s]" for d in out),
                flush=True,
            )
        return out
