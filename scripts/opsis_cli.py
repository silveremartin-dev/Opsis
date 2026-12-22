"""
Opsis Headless Video-to-3D-Object Pipeline & CLI (`scripts/opsis_cli.py`).

Autonomous command-line engine converting YouTube URLs or local videos (with or
without hard cuts, with or without human hands) into metric, multi-view textured
3D object assets (`.obj`, `.mtl`, `.png`) and Studio-ready scene metadata.

Pipeline Stages:
0. Auto-slice multi-cut videos into clean 0-cut shots (`AutomatedVideoSlicer`).
1. Full-clip multi-object discovery + multi-angle unoccluded RGBA crop harvesting
   (`discover_scene_object_tracks` + `Florence2ObjectDetector`).
2. VLM Identification (`Gemini Vision`) + Web Physical Grounding + Hand-Ruler
   Metric Scale Arbitrator (`arbitrate_metric_object_dims`).
3. Single-engine 3D reconstruction (`Hunyuan3D-2mini`, `SF3D` fallback) + 6-face
   multi-view photographic texture baking (`bake_multiview_texture_onto_obj`),
   recording `mesh_solver` and exact `[frame_appear, frame_disappear]` per object.
4. Cross-cut object Re-ID (`reidentify_objects_across_cuts`) and Studio JSON +
   `.zip` bundle export.

Usage:
    python scripts/opsis_cli.py process --mp4 clip.mp4 --has-hands --use-gpu --out-dir ./opsis_out
    python scripts/opsis_cli.py process "https://www.youtube.com/watch?v=StZCIDBKI-A" --has-hands --use-gpu
"""

import argparse
import glob
import json
import os
import sys
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from opsis.florence2_detector import Florence2ObjectDetector, unload_florence2
from opsis.grounded_sam2_detector import unload_depth_pro
from opsis.hoi_contact_refiner import refine_hoi_contact_poses
from opsis.mesh_qa import audit_reconstructed_object_3d
from opsis.metric_scale_graph import ScaleNodeInput, solve_scene_relative_scales
from opsis.multiview_geometry import (
    estimate_multiview_orbit_geometry,
    order_crops_for_six_face_baking,
    unload_multiview_models,
)
from opsis.object_3d_plugins import unload_3d_plugins
from opsis.object_mesh_3d_gen import export_coacd_collision_parts
from opsis.object_solver import (
    ObjectObservation,
    ObjectTrack,
    arbitrate_metric_object_dims,
    bake_multiview_texture_onto_obj,
    discover_scene_object_tracks,
)
from opsis.praxis_bridge import export_praxis_object_pack
from opsis.scene_object_registry import (
    DynamicSceneObjectRegistry,
    _semantic_object_family,
    infer_role_and_function,
)
from opsis.segmentation_backends import compute_semantic_hand_mask, refine_object_cutout_rgba, unload_segmentation_models
from opsis.visual_object_identifier import VisualObjectIdentifier
from opsis.visual_reid import reidentify_objects_multimodal, unload_dinov2
from opsis.web_physical_grounding import PhysicalSpecResolver
from src.ingestion.automated_slicer import AutomatedVideoSlicer, download_and_auto_slice_youtube
from opsis.object_solver import (
    arbitrate_metric_object_dims,
    bake_multiview_texture_onto_obj,
    discover_scene_object_tracks,
)
from src.pose_extraction.youtube_object_tracker import estimate_youtube_camera_intrinsics

CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
MODELS_DIR = os.path.join(REPO_ROOT, "data", "models")
DEFAULT_CACHE_DIR = os.path.join(REPO_ROOT, "data", "clip_cache")


def compute_opsis_fingerprint(
    has_hands: bool = True,
    use_gpu: bool = False,
    object_3d_plugin: str = "hunyuan3d",
    mp4_path: str = "",
) -> str:
    """
    Computes a deterministic SHA-256 fingerprint across core Opsis pipeline modules,
    active CLI flags, and source MP4 identity. Any code/flag/video edit marks cached
    clips dirty automatically.
    """
    import hashlib

    tracked = [
        "opsis/object_solver.py",
        "opsis/segmentation_backends.py",
        "opsis/multiview_geometry.py",
        "opsis/metric_scale_graph.py",
        "opsis/visual_object_identifier.py",
        "opsis/web_physical_grounding.py",
        "opsis/florence2_detector.py",
        "opsis/scene_object_registry.py",
        "opsis/grounded_sam2_detector.py",
        "opsis/object_3d_plugins.py",
        "opsis/object_mesh_3d_gen.py",
        "opsis/gemini_3d_builder.py",
        "opsis/video_tracker.py",
        "opsis/visual_reid.py",
        "opsis/mesh_qa.py",
        "scripts/opsis_cli.py",
    ]
    h = hashlib.sha256()
    for rel in tracked:
        p = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(p):
            h.update(rel.encode("utf-8"))
            with open(p, "rb") as f:
                h.update(f.read().replace(b"\r\n", b"\n"))
    h.update(f"|hands={int(has_hands)}|gpu={int(use_gpu)}|3d={object_3d_plugin}".encode("utf-8"))
    if mp4_path and os.path.isfile(mp4_path):
        st = os.stat(mp4_path)
        h.update(f"|size={st.st_size}".encode("utf-8"))
        with open(mp4_path, "rb") as mf:
            h.update(mf.read(65536))
    return h.hexdigest()[:16]


def _restore_opsis_clip_cache(clip_id: str, expected_fp: str, cache_dir: str) -> Optional[Dict]:
    """Restores a clean (non-dirty) clip from `cache_dir/<clip_id>/` into local `data/`."""
    import shutil

    if not cache_dir:
        return None
    cdir = os.path.join(cache_dir, clip_id)
    man_p = os.path.join(cdir, "cache_manifest.json")
    traj_src = os.path.join(cdir, f"{clip_id}_trajectory.json")
    meta_src = os.path.join(cdir, f"{clip_id}.json")
    if not (os.path.isfile(man_p) and os.path.isfile(traj_src) and os.path.isfile(meta_src)):
        return None
    try:
        with open(man_p, "r", encoding="utf-8") as mf:
            m = json.load(mf)
        if m.get("pipeline_fingerprint") != expected_fp or m.get("dirty", True):
            return None
        shutil.copy2(traj_src, os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json"))
        shutil.copy2(meta_src, os.path.join(CLIPS_DIR, f"{clip_id}.json"))
        for fp in glob.glob(os.path.join(cdir, f"{clip_id}_workpiece*")) + glob.glob(os.path.join(cdir, f"{clip_id}_obj*")):
            shutil.copy2(fp, os.path.join(MODELS_DIR, os.path.basename(fp)))
        return m
    except Exception:
        return None


def _save_opsis_clip_cache(clip_id: str, fp: str, cache_dir: str, summary: Dict) -> None:
    """Persists a completed clip's trajectory, metadata, and 3D meshes to `cache_dir/<clip_id>/`."""
    import shutil

    if not cache_dir:
        return
    try:
        cdir = os.path.join(cache_dir, clip_id)
        os.makedirs(cdir, exist_ok=True)
        for src in (
            os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json"),
            os.path.join(CLIPS_DIR, f"{clip_id}.json"),
        ):
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(cdir, os.path.basename(src)))
        for fp_m in glob.glob(os.path.join(MODELS_DIR, f"{clip_id}_workpiece*")) + glob.glob(os.path.join(MODELS_DIR, f"{clip_id}_obj*")):
            if os.path.isfile(fp_m):
                shutil.copy2(fp_m, os.path.join(cdir, os.path.basename(fp_m)))
        man = dict(summary)
        man["pipeline_fingerprint"] = fp
        man["dirty"] = False
        with open(os.path.join(cdir, "cache_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(man, mf, indent=2)
    except Exception:
        pass


def _compute_pass1_fingerprint(mp4_path: str, video_ctx: str = "") -> str:
    """Fingerprint for Stage-1 Gemini 1-FPS discovery (invalidated only if MP4, title, or identifier code changes)."""
    import hashlib

    h = hashlib.sha256()
    id_p = os.path.join(REPO_ROOT, "opsis", "visual_object_identifier.py")
    if os.path.isfile(id_p):
        with open(id_p, "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    h.update(f"|ctx={video_ctx}".encode("utf-8"))
    if mp4_path and os.path.isfile(mp4_path):
        st = os.stat(mp4_path)
        h.update(f"|size={st.st_size}".encode("utf-8"))
        with open(mp4_path, "rb") as mf:
            h.update(mf.read(65536))
    return h.hexdigest()[:16]


def _load_pass1_gemini_cache(clip_id: str, expected_p1_fp: str, cache_dir: str) -> Optional[List[Dict]]:
    """Loads cached Pass-1 Gemini 1-FPS grounded detections for `clip_id` (0 API calls on hit)."""
    import base64

    if not cache_dir:
        return None
    p = os.path.join(cache_dir, clip_id, "pass1_gemini1fps.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("pass1_fingerprint") != expected_p1_fp:
            return None
        objs = payload.get("objects") or []
        for o in objs:
            if isinstance(o.get("crop_jpeg_b64"), str):
                o["crop_jpeg"] = base64.b64decode(o.pop("crop_jpeg_b64"))
            for mc in (o.get("multi_angle_crops") or []):
                if isinstance(mc.get("crop_jpeg_b64"), str):
                    mc["crop_jpeg"] = base64.b64decode(mc.pop("crop_jpeg_b64"))
            if isinstance(o.get("confirmed_slots"), dict):
                o["confirmed_slots"] = {int(k): (int(v[0]), list(v[1])) for k, v in o["confirmed_slots"].items()}
        return objs if objs else None
    except Exception:
        return None


def _save_pass1_gemini_cache(clip_id: str, p1_fp: str, g_objs: List[Dict], cache_dir: str) -> None:
    """Persists Pass-1 Gemini 1-FPS detections immediately so API results are never lost on crash or rerun."""
    import base64

    if not cache_dir or not g_objs:
        return
    try:
        cdir = os.path.join(cache_dir, clip_id)
        os.makedirs(cdir, exist_ok=True)
        ser_objs = []
        for o in g_objs:
            rec = {k: v for k, v in o.items() if k not in ("crop_jpeg", "multi_angle_crops", "confirmed_slots")}
            if isinstance(o.get("crop_jpeg"), (bytes, bytearray)):
                rec["crop_jpeg_b64"] = base64.b64encode(o["crop_jpeg"]).decode("ascii")
            ser_mc = []
            for mc in (o.get("multi_angle_crops") or []):
                mc_rec = {k: v for k, v in mc.items() if k != "crop_jpeg"}
                if isinstance(mc.get("crop_jpeg"), (bytes, bytearray)):
                    mc_rec["crop_jpeg_b64"] = base64.b64encode(mc["crop_jpeg"]).decode("ascii")
                ser_mc.append(mc_rec)
            rec["multi_angle_crops"] = ser_mc
            if isinstance(o.get("confirmed_slots"), dict):
                rec["confirmed_slots"] = {str(k): [int(v[0]), list(v[1])] for k, v in o["confirmed_slots"].items()}
            ser_objs.append(rec)
        tmp_p = os.path.join(cdir, "pass1_gemini1fps.json.tmp")
        out_p = os.path.join(cdir, "pass1_gemini1fps.json")
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump({"pass1_fingerprint": p1_fp, "objects": ser_objs}, f)
        os.replace(tmp_p, out_p)
    except Exception:
        pass


def _restore_cached_3d_mesh(clip_id: str, cache_dir: str, suffix: str = "workpiece") -> Optional[str]:
    """Copies previously generated `<clip_id>_<suffix>.*` meshes from cache (used by `--reuse-3d-meshes`)."""
    import shutil

    out_obj = os.path.join(MODELS_DIR, f"{clip_id}_{suffix}.obj")
    if os.path.isfile(out_obj):
        return out_obj
    if not cache_dir:
        return None
    cdir = os.path.join(cache_dir, clip_id)
    cached_obj = os.path.join(cdir, f"{clip_id}_{suffix}.obj")
    if not os.path.isfile(cached_obj):
        return None
    try:
        for fp_m in glob.glob(os.path.join(cdir, f"{clip_id}_{suffix}*")):
            shutil.copy2(fp_m, os.path.join(MODELS_DIR, os.path.basename(fp_m)))
        return out_obj if os.path.isfile(out_obj) else None
    except Exception:
        return None


def _save_cached_3d_mesh(clip_id: str, cache_dir: str, suffix: str = "workpiece") -> None:
    """Incrementally persists `<clip_id>_<suffix>.*` meshes into `cache_dir` right after Pass 6 builds them."""
    import shutil

    if not cache_dir:
        return
    try:
        cdir = os.path.join(cache_dir, clip_id)
        os.makedirs(cdir, exist_ok=True)
        for fp_m in glob.glob(os.path.join(MODELS_DIR, f"{clip_id}_{suffix}*")):
            if os.path.isfile(fp_m):
                shutil.copy2(fp_m, os.path.join(cdir, os.path.basename(fp_m)))
    except Exception:
        pass


def reidentify_objects_across_cuts(shot_tracks: List[Dict], use_gpu: bool = False) -> List[Dict]:
    """
    Merges object tracks discovered across multiple 0-cut shots of the same parent
    video using fused DINOv2 (GPU) / HSV+Lab+Shape visual embeddings, semantic
    family matching, and metric scale compatibility.
    """
    records, _ = reidentify_objects_multimodal(shot_tracks, use_gpu=use_gpu)
    return records


def extract_objects_from_shot(
    mp4_path: str,
    has_hands: bool = True,
    use_gpu: bool = False,
    object_3d_plugin: str = "hunyuan3d",
    source_url: str = "",
) -> Dict:
    """
    Runs the complete Opsis 4-stage object extraction pipeline on a single 0-cut MP4 shot
    and writes Studio-ready `data/clips/<cid>.json`, `data/processed/<cid>_trajectory.json`,
    and `data/models/<cid>_*.obj/.mtl/.png`.
    """
    os.makedirs(CLIPS_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    clip_id = os.path.splitext(os.path.basename(mp4_path))[0]
    cap = cv2.VideoCapture(mp4_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.release()
    dur_sec = round(n_frames / max(fps, 1.0), 2)

    fx, fy, cx, cy = estimate_youtube_camera_intrinsics(w, h)
    z_ref_mm = 750.0
    per_obj_depths: Dict[str, float] = {}

    # Stage 1: Full-clip multi-object discovery & multi-angle RGBA crop harvesting
    tracks = discover_scene_object_tracks(
        video_path=mp4_path,
        rh_2d_seq=None,
        lh_2d_seq=None,
        sample_interval_sec=1.0,
        max_objects=6,
        has_hands=has_hands,
        use_gpu=use_gpu,
    )
    print(
        f"[OPSIS] {clip_id}: discovered {len(tracks)} track(s) (has_hands={has_hands}): "
        + ", ".join(f"{t.track_id}[f={t.frame_appear}..{t.frame_disappear}, views={len(t.harvested_views)}]" for t in tracks),
        flush=True,
    )

    # Refine primary track's harvested RGBA cutouts with BiRefNet / RMBG-2.0 on GPU, then free VRAM/RAM
    seg_backend = "passthrough"
    if use_gpu and tracks:
        for v in (tracks[0].harvested_views or []):
            if v.crop_rgba is not None:
                v.crop_rgba, seg_backend = refine_object_cutout_rgba(v.crop_rgba, use_gpu=True)
        unload_segmentation_models()

    # Per-object metric Depth-Pro calibration across co-visible keyframes (when GPU available)
    if use_gpu and tracks:
        try:
            from opsis.grounded_sam2_detector import estimate_per_object_metric_depths
            tb_map = {tr.track_id: {o.frame_idx: o.bbox_norm for o in (tr.observations or [])} for tr in tracks}
            dp = estimate_per_object_metric_depths(mp4_path, tb_map, device="cuda", max_keyframes=3)
            if dp is not None:
                fx, fy, cx, cy, z_ref_mm, per_obj_depths = dp
        except Exception as e:
            print(f"  [!] DepthPro per-object depth skipped ({e})", flush=True)

    # Stage 2: Multi-View Camera-Motion / Object-Rotation Inversion (VGGT -> MASt3R -> OpenCV SfM)
    track_mv_geom: Dict[str, Dict] = {}
    primary_mv_geom_obj = None
    for idx_t, tr in enumerate(tracks):
        t_crops = [v.crop_rgba for v in (tr.harvested_views or []) if v.crop_rgba is not None]
        mv_res = estimate_multiview_orbit_geometry(t_crops, use_gpu=use_gpu, focal_px=fx)
        track_mv_geom[tr.track_id] = mv_res.to_dict()
        if idx_t == 0:
            primary_mv_geom_obj = mv_res

    # Stage 3: Multi-View Contact Sheet VLM ID (Gemini Vision) + Web Grounding + Relative Metric Scale Graph
    identifier = VisualObjectIdentifier()
    resolver = PhysicalSpecResolver(allow_web_lookup=True)
    primary_tr = tracks[0] if tracks else None
    primary_crops = [v.crop_rgba for v in (primary_tr.harvested_views or []) if v.crop_rgba is not None] if primary_tr else []
    vis_res = (
        identifier.identify_from_multiview_crops(primary_crops, hint_label=clip_id, allow_web_lookup=True)
        if len(primary_crops) >= 2 else None
    ) or identifier.identify_and_ground(video_path=mp4_path, hint_label=clip_id, allow_web_lookup=True)
    vm = (vis_res or {}).get("visual_match") or {}
    vlm_name = vm.get("identified_name") if vm.get("provider") != "catalog_fallback" else clip_id
    vlm_dims = vm.get("estimated_dims_mm")
    vlm_mass = vm.get("estimated_mass_g")
    spec = resolver.resolve(vlm_name or clip_id, visual_dims_mm=vlm_dims)

    dims = list(spec.dims_mm)
    mass_g = float(vlm_mass) if (vlm_mass and ("vlm_dims" in spec.source or spec.source == "volumetric_density_estimate")) else float(spec.mass_g)
    primary_scale_source = spec.source

    # Hand-Ruler / visual scale sanity check when hands are present
    if has_hands and primary_tr is not None:
        z_primary = per_obj_depths.get(primary_tr.track_id, z_ref_mm * 0.68)
        pseudo_hand = [[[0.0, 0.0, z_primary] for _ in range(21)] for _ in range(n_frames)]
        dims, scale_info = arbitrate_metric_object_dims(
            track=primary_tr,
            rh_3d=pseudo_hand,
            lh_3d=None,
            fx=fx, fy=fy, img_w=w, img_h=h,
            vlm_or_catalog_dims_mm=dims,
        )
        primary_scale_source = str(scale_info.get("source", primary_scale_source))
        print(f"  [SCALE] {clip_id}: {dims} mm ({primary_scale_source})", flush=True)

    # Jointly solve relative metric scales across ALL co-visible tracks in the scene
    scale_nodes: List[ScaleNodeInput] = []
    for idx_t, tr in enumerate(tracks):
        bboxes_by_frame = {obs.frame_idx: obs.bbox_norm for obs in (tr.observations or [])}
        mv_ar = (track_mv_geom.get(tr.track_id) or {}).get("estimated_aspect_ratios")
        scale_nodes.append(ScaleNodeInput(
            object_id=tr.track_id,
            prior_dims_mm=dims if idx_t == 0 else list(tr.dims_mm),
            prior_source=primary_scale_source if idx_t == 0 else "default",
            prior_confidence=0.95 if idx_t == 0 else 0.25,
            frame_bboxes_norm=bboxes_by_frame,
            median_depth_mm=per_obj_depths.get(tr.track_id, z_ref_mm * 0.68 if idx_t == 0 else None),
            multiview_aspect_ratios=mv_ar,
        ))
    solved_scales, scale_graph_audit = solve_scene_relative_scales(
        scale_nodes, img_w=w, img_h=h, fx=fx, z_ref_mm=z_ref_mm * 0.68
    )
    for tr in tracks:
        if tr.track_id in solved_scales:
            tr.dims_mm = solved_scales[tr.track_id]
    if primary_tr is not None and primary_tr.track_id in solved_scales:
        dims = solved_scales[primary_tr.track_id]

    # Stage 4: Multi-View 3D Mesh Reconstruction (Hunyuan3D-2mv -> Hunyuan3D-2mini -> SF3D -> Silhouette)
    #          + Pose-Aware 6-Face Multi-View Bake + Optional CoACD MuJoCo Collision Export
    obj_url_out = ""
    out_obj = os.path.join(MODELS_DIR, f"{clip_id}_workpiece.obj")
    collision_obj_path = None
    mesh_solver_used = "None (CPU discovery)"
    if use_gpu and primary_tr and primary_crops:
        try:
            from opsis.object_3d_plugins import reconstruct_object_3d_multiview

            ordered_crops = (
                order_crops_for_six_face_baking(primary_crops, primary_mv_geom_obj)
                if primary_mv_geom_obj is not None else primary_crops
            )
            valid_ordered = [c for c in ordered_crops if c is not None] or primary_crops
            built_obj, backend_used = reconstruct_object_3d_multiview(
                crops_rgba=valid_ordered,
                target_dims_mm=dims,
                out_obj_path=out_obj,
                object_name=spec.name,
                plugin_mode=object_3d_plugin,
                allow_silhouette_fallback=True,
            )
            mesh_solver_used = backend_used or object_3d_plugin
            if built_obj and os.path.isfile(out_obj):
                bake_multiview_texture_onto_obj(out_obj, valid_ordered, dims, out_obj_path=out_obj)
                mv_tag = primary_mv_geom_obj.backend if primary_mv_geom_obj else "multiview"
                mesh_solver_used = f"{mesh_solver_used} + {mv_tag} 6-Face Bake ({len(primary_crops)} views)"
                obj_url_out = f"/data/models/{clip_id}_workpiece.obj"
                collision_obj_path = export_coacd_collision_parts(out_obj)
        except Exception as e:
            print(f"  [!] 3D reconstruction failed for {clip_id}: {e}", flush=True)

    # Stage 5: Multi-Object Registry (Florence-2 full-clip scan + Gemini Vision + semantic deduplication)
    registry_records = DynamicSceneObjectRegistry(allow_web_lookup=True).build_registry(
        video_path=mp4_path,
        fps=fps,
        n_frames=n_frames,
        primary_name=spec.name,
        primary_dims_mm=dims,
        primary_mass_g=mass_g,
        primary_material=spec.material,
        primary_obj_url=obj_url_out or None,
        rh_3d=[[[0.0, 0.0, 0.0]] * 21 for _ in range(n_frames)],
        lh_3d=[[[0.0, 0.0, 0.0]] * 21 for _ in range(n_frames)],
        rh_2d=[[[-1.0, -1.0]] * 21 for _ in range(n_frames)],
        lh_2d=[[[-1.0, -1.0]] * 21 for _ in range(n_frames)],
        grasp_summary={"primary_holder": "RH" if has_hands else "TABLETOP"},
        visual_match=vm if vm else None,
        clip_id=clip_id,
        models_dir=MODELS_DIR,
        reconstruct_secondary_3d=bool(use_gpu),
        object_3d_plugin=object_3d_plugin,
    )
    scene_objects_full = []
    for idx_r, r in enumerate(registry_records):
        d = r.to_full_dict()
        d["mesh_solver"] = mesh_solver_used if idx_r == 0 else (f"{object_3d_plugin} (SAM-2)" if d.get("obj_url") else d.get("provider", "florence2+gemini_vision"))
        if idx_r == 0 and primary_tr is not None:
            d["frame_appear"] = int(primary_tr.frame_appear)
            d["frame_disappear"] = int(primary_tr.frame_disappear)
            d["t_appear_sec"] = round(primary_tr.frame_appear / max(fps, 1.0), 2)
            d["t_disappear_sec"] = round(primary_tr.frame_disappear / max(fps, 1.0), 2)
        scene_objects_full.append(d)

    # Build smooth per-frame 3D object trajectory by pinhole-lifting observed 2D track centroids
    # (instead of freezing the object at [0, 0, z])
    z_obj_mm = float(per_obj_depths.get(primary_tr.track_id, z_ref_mm * 0.65)) if primary_tr else float(z_ref_mm * 0.65)
    kf_pos: Dict[int, List[float]] = {}
    if primary_tr and primary_tr.observations:
        for obs in primary_tr.observations:
            u_px = 0.5 * (obs.bbox_norm[0] + obs.bbox_norm[2]) * w
            v_px = 0.5 * (obs.bbox_norm[1] + obs.bbox_norm[3]) * h
            x_mm = (u_px - cx) * z_obj_mm / max(fx, 1.0)
            y_mm = -(v_px - cy) * z_obj_mm / max(fy, 1.0)
            kf_pos[int(obs.frame_idx)] = [round(x_mm, 2), round(y_mm, 2), round(z_obj_mm, 2)]
    sorted_kfs = sorted(kf_pos.keys())

    frames = []
    for i in range(n_frames):
        if not sorted_kfs:
            pos_i = [0.0, 0.0, round(z_obj_mm, 2)]
        elif i <= sorted_kfs[0]:
            pos_i = kf_pos[sorted_kfs[0]]
        elif i >= sorted_kfs[-1]:
            pos_i = kf_pos[sorted_kfs[-1]]
        else:
            # Linear interpolation between bracketing keyframes
            lo = max(k for k in sorted_kfs if k <= i)
            hi = min(k for k in sorted_kfs if k >= i)
            if lo == hi:
                pos_i = kf_pos[lo]
            else:
                alpha_t = (i - lo) / float(hi - lo)
                pos_i = [round((1.0 - alpha_t) * kf_pos[lo][k] + alpha_t * kf_pos[hi][k], 2) for k in range(3)]
        frames.append({
            "t": round(i / max(fps, 1.0), 4),
            "workpiece_pos": pos_i,
            "workpiece_quat": [0.0, 0.0, 0.0, 1.0],
        })

    # Real quantitative 3D Auto-QA audit (mesh geometry, dim accuracy, silhouette IoU, angular coverage)
    yield_audit = audit_reconstructed_object_3d(
        obj_path=out_obj if (obj_url_out and os.path.isfile(out_obj)) else None,
        target_dims_mm=dims,
        multiview_coverage=primary_mv_geom_obj.coverage_score if primary_mv_geom_obj else 0.0,
        reference_crop_rgba=primary_crops[0] if primary_crops else None,
    )

    traj = {
        "clip_id": clip_id,
        "engine": "Opsis",
        "has_hands": has_hands,
        "youtube_url": source_url,
        "fps": round(fps, 2),
        "workpiece_name": spec.name,
        "workpiece_dims_mm": {"width": dims[0], "depth": dims[1], "height": dims[2]},
        "workpiece_physics": {"estimated_mass_g": round(mass_g, 1)},
        "camera_intrinsics": {"fx": round(fx, 2), "fy": round(fy, 2), "cx": round(cx, 2), "cy": round(cy, 2)},
        "camera_three": {"position": [0.0, 0.0, round(z_ref_mm, 1)], "target": [0.0, 0.0, 0.0], "fov_y_deg": 42.0},
        "visual_object_id": vm if vm else None,
        "physical_spec": spec.to_dict(),
        "multiview_geometry": track_mv_geom,
        "scale_graph_audit": scale_graph_audit,
        "sota_bricks_used": {
            "segmentation_matting": seg_backend,
            "multiview_inversion": primary_mv_geom_obj.backend if primary_mv_geom_obj else "single_view",
            "metric_scale_graph": "log_linear_covisibility_wls",
            "per_object_depth": "depth_pro_multi_kf" if per_obj_depths else "pinhole_reference",
            "mesh_3d_solver": mesh_solver_used,
            "collision_coacd": os.path.basename(collision_obj_path) if collision_obj_path else None,
            "hoi_contact_refiner": "easyhoi_hold_contact_sdf (available)" if has_hands else "disabled (no_hands)",
        },
        "scene_objects": scene_objects_full,
        "obj_url": obj_url_out or None,
        "yield_audit": yield_audit,
        "frames": frames,
    }
    traj_path = os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json")
    with open(traj_path, "w", encoding="utf-8") as f:
        json.dump(traj, f)

    meta_path = os.path.join(CLIPS_DIR, f"{clip_id}.json")
    meta_obj = {
        "id": clip_id,
        "clip_id": clip_id,
        "video_url": f"/data/clips/{os.path.basename(mp4_path)}",
        "source_url": source_url,
        "workpiece": spec.name,
        "has_hands": has_hands,
        "duration_sec": dur_sec,
        "fps": round(fps, 2),
        "total_frames": n_frames,
        "obj_url": obj_url_out,
        "yield_audit": yield_audit,
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta_obj, mf, indent=2)

    return {
        "clip_id": clip_id,
        "trajectory_path": traj_path,
        "obj_url": obj_url_out,
        "mesh_solver": mesh_solver_used,
        "num_objects": len(scene_objects_full),
        "tracks": tracks,
    }


_YT_OEMBED_TITLE_CACHE: Dict[str, str] = {}


def _fetch_youtube_oembed_title(vid_id: str) -> str:
    """Fetches the public YouTube video title via YouTube's free oEmbed API (cached)."""
    if not vid_id or len(vid_id) < 8:
        return ""
    if vid_id in _YT_OEMBED_TITLE_CACHE:
        return _YT_OEMBED_TITLE_CACHE[vid_id]
    title = ""
    try:
        import urllib.parse
        import urllib.request
        oembed_url = (
            "https://www.youtube.com/oembed?url="
            + urllib.parse.quote(f"https://www.youtube.com/watch?v={vid_id}", safe="")
            + "&format=json"
        )
        req = urllib.request.Request(oembed_url, headers={"User-Agent": "OpsisVideoContext/1.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        t = str(data.get("title") or "").strip()
        auth = str(data.get("author_name") or "").strip()
        title = f"{t} ({auth})" if (t and auth) else t
    except Exception:
        title = ""
    _YT_OEMBED_TITLE_CACHE[vid_id] = title
    return title


def _resolve_video_title_context(clip_id: str) -> str:
    """
    Recovers human-readable video title / product context from `data/youtube_curated_sources.json`,
    `data/clips/<clip_id>.json`, or YouTube's public oEmbed API so Gemini Vision receives
    the same source-video context a human sees (e.g. 'Victorinox Swiss Army Knife').
    """
    vid_id = ""
    if clip_id.startswith("yt_") and "_shot" in clip_id:
        vid_id = clip_id[3:].split("_shot")[0]
    curated_p = os.path.join(REPO_ROOT, "data", "youtube_curated_sources.json")
    if vid_id and os.path.isfile(curated_p):
        try:
            with open(curated_p, "r", encoding="utf-8") as f:
                sources = json.load(f)
            entries = sources.get("sources") if isinstance(sources, dict) else (sources if isinstance(sources, list) else [])
            for item in (entries or []):
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or item.get("youtube_url") or "")
                if vid_id in url:
                    parts = [item.get("workpiece") or item.get("title") or "", item.get("channel") or "", item.get("notes") or ""]
                    ctx = " — ".join(str(p).strip() for p in parts if p and str(p).strip())
                    if ctx:
                        return ctx
        except Exception:
            pass
    if vid_id:
        oembed_title = _fetch_youtube_oembed_title(vid_id)
        if oembed_title:
            return oembed_title
    meta_p = os.path.join(CLIPS_DIR, f"{clip_id}.json")
    if os.path.isfile(meta_p):
        try:
            with open(meta_p, "r", encoding="utf-8") as f:
                m = json.load(f)
            wp = str(m.get("workpiece") or "").strip()
            if wp and wp.lower() not in ("unknown object", "scene object", "manipulated object") and not wp.startswith("yt_"):
                return wp
        except Exception:
            pass
    return ""


def _filter_spurious_grounded_objects(
    raw_objs: List[Dict],
    w: int,
    h: int,
    has_hands: bool,
) -> List[Dict]:
    """
    Geometric & semantic hygiene filter applied to BOTH Gemini Vision and Florence-2
    detections before SAM-2/Hunyuan3D:
      1. Drops full-frame (>88%) or top-edge background strips (towels/tablecloths).
      2. Drops wrist/hand-dominated crops (>58% skin pixels when `has_hands=True`).
      3. Drops nested sub-box fragments (>=72% contained inside a larger non-distinct box).
    """
    kept: List[Dict] = []
    img_area = max(1.0, float(w * h))
    for fo in (raw_objs or []):
        bb = fo.get("best_bbox")
        if not bb or len(bb) != 4:
            continue
        # Trust Gemini-1FPS explicit semantic detections directly (only apply crude geometric/skin heuristics to Florence-2)
        if fo.get("provider") == "gemini_vision_grounded":
            kept.append(fo)
            continue
        x0, y0, x1, y1 = [float(v) for v in bb]
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        area_frac = (bw * bh) / img_area
        if area_frac > 0.88:
            continue
        if bw >= 0.82 * w and y0 <= 0.02 * h and y1 <= 0.68 * h:
            continue
        # Reject skin/wrist-dominated false positives ONLY on non-Gemini fallbacks (Gemini already excludes hands/skin,
        # and YCrCb skin heuristic can false-positive on warm-lit/wooden/beige objects or close-up handheld controllers)
        if has_hands and fo.get("provider") != "gemini_vision_grounded" and fo.get("crop_jpeg"):
            try:
                bgr_c = cv2.imdecode(np.frombuffer(fo["crop_jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr_c is not None and bgr_c.size > 0:
                    hm, _ = compute_semantic_hand_mask(bgr_c, has_hands=True)
                    if float(np.mean(hm > 0)) > 0.58:
                        continue
            except Exception:
                pass
        kept.append(fo)

    # Suppress nested sub-box fragments ONLY when both belong to the SAME semantic family
    # (never suppress a distinct object like a DualSense Edge controller or knife in front of its packaging box!)
    final: List[Dict] = []
    generic_frag_terms = ("fragment", "corner", "section", "object")
    for i, a in enumerate(kept):
        if a.get("provider") == "gemini_vision_grounded":
            final.append(a)
            continue
        ax0, ay0, ax1, ay1 = [float(v) for v in a["best_bbox"]]
        area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
        lbl_a = str(a.get("label") or "").lower()
        fam_a = _semantic_object_family(lbl_a)
        is_generic_frag = any(t in lbl_a.split() for t in generic_frag_terms)
        nested_dup = False
        for j, b in enumerate(kept):
            if i == j:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in b["best_bbox"]]
            area_b = max(1.0, (bx1 - bx0) * (by1 - by0))
            if area_b <= area_a * 1.15:
                continue
            fam_b = _semantic_object_family(str(b.get("label") or "").lower())
            if fam_a != fam_b and not is_generic_frag:
                continue
            ix0, iy0 = max(ax0, bx0), max(ay0, by0)
            ix1, iy1 = min(ax1, bx1), min(ay1, by1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if (inter / area_a) >= 0.78:
                nested_dup = True
                break
        if not nested_dup:
            final.append(a)
    return final or kept[:1]


def _convert_grounded_dicts_to_tracks(
    raw_objs: List[Dict],
    w: int,
    h: int,
    fps: float,
    has_hands: bool,
    max_objects: int = 6,
) -> List[ObjectTrack]:
    """Converts Gemini-grounded or Florence-2 object dicts into canonical `ObjectTrack` instances."""
    raw_objs = _filter_spurious_grounded_objects(raw_objs, w, h, has_hands=has_hands)
    tracks: List[ObjectTrack] = []
    for idx_f, fo in enumerate(raw_objs[:max_objects]):
        bb = fo.get("best_bbox") or [0, 0, w, h]
        x0, y0, x1, y1 = [int(round(v)) for v in bb]
        bbox_norm = (
            max(0.0, x0 / max(float(w), 1.0)),
            max(0.0, y0 / max(float(h), 1.0)),
            min(1.0, x1 / max(float(w), 1.0)),
            min(1.0, y1 / max(float(h), 1.0)),
        )
        area_norm = max(0.001, (bbox_norm[2] - bbox_norm[0]) * (bbox_norm[3] - bbox_norm[1]))
        ar = (x1 - x0) / max(1.0, float(y1 - y0))

        views: List[ObjectObservation] = []
        raw_crops = fo.get("multi_angle_crops") or (
            [{"frame_idx": int(fo.get("best_frame_idx", 0)), "crop_jpeg": fo.get("crop_jpeg", b"")}]
            if fo.get("crop_jpeg") else []
        )
        for mc in raw_crops[:6]:
            jb = mc.get("crop_jpeg") or b""
            if not jb:
                continue
            bgr_c = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr_c is None or bgr_c.shape[0] < 16 or bgr_c.shape[1] < 16:
                continue
            hand_m, _ = compute_semantic_hand_mask(bgr_c, has_hands=has_hands)
            alpha = np.where(hand_m > 0, 0, 255).astype(np.uint8)
            rgba_c = np.dstack([cv2.cvtColor(bgr_c, cv2.COLOR_BGR2RGB), alpha])
            f_i = int(mc.get("frame_idx", fo.get("best_frame_idx", 0)))
            views.append(ObjectObservation(
                frame_idx=f_i,
                time_sec=round(f_i / max(fps, 1.0), 3),
                bbox_norm=bbox_norm,
                area_norm=round(area_norm, 4),
                aspect_ratio=round(ar, 3),
                sharpness=120.0,
                hand_overlap=float(np.mean(hand_m > 0)),
                near_hand="RH" if has_hands else "NONE",
                score=float(fo.get("detections_count", 1)),
                crop_rgba=rgba_c,
            ))

        fa = int(fo.get("frame_appear", 0))
        fd = int(fo.get("frame_disappear", fa))
        tr = ObjectTrack(
            track_id=f"obj_{idx_f}",
            label=str(fo.get("label", f"object_{idx_f}")),
            is_manipulated=bool(fo.get("is_manipulated", idx_f == 0)),
            held_by="RH" if (has_hands and idx_f == 0) else ("LH" if has_hands else "TABLETOP"),
            frame_appear=fa,
            frame_disappear=fd,
            t_appear_sec=round(fa / max(fps, 1.0), 2),
            t_disappear_sec=round(fd / max(fps, 1.0), 2),
            motion_energy=0.05,
            observations=list(views),
            harvested_views=list(views),
        )
        tr.best_bbox = [x0, y0, x1, y1]
        tr.best_frame_idx = int(fo.get("best_frame_idx", fa))
        tr.intervals = fo.get("intervals") or [{"t_in": tr.t_appear_sec, "t_out": tr.t_disappear_sec, "frame_in": fa, "frame_out": fd}]
        tr.vlm_dims_mm = fo.get("estimated_dims_mm")
        tr.vlm_mass_g = fo.get("estimated_mass_g")
        tr.vlm_provider = fo.get("provider", "")
        tr.gemini_model = fo.get("gemini_model", "")
        c_slots = fo.get("confirmed_slots") or {}
        tr.confirmed_bboxes_by_frame = {int(fi): list(bb_px) for (_s, (fi, bb_px)) in c_slots.items()}
        tr.cut_frames = list(fo.get("cut_frames") or [])
        tracks.append(tr)
    return tracks


def _discover_tracks_florence2_first(
    mp4_path: str,
    w: int,
    h: int,
    fps: float,
    dur_sec: float,
    has_hands: bool,
    max_objects: int = 6,
) -> Tuple[List[ObjectTrack], List[Dict]]:
    """Offline GPU fallback: runs `Florence2ObjectDetector` across the full clip."""
    scan_interval = max(1.2, min(2.5, dur_sec / 20.0)) if dur_sec > 0 else 2.0
    try:
        florence_objs = Florence2ObjectDetector().scan_video_objects(
            mp4_path, interval_sec=scan_interval, max_frames=24
        )
    except Exception:
        florence_objs = []
    if not florence_objs:
        return [], []
    return _convert_grounded_dicts_to_tracks(florence_objs, w, h, fps, has_hands, max_objects=max_objects), florence_objs


def _segment_tracks_with_sam2_batch(states: List[Dict], has_hands: bool) -> str:
    """
    Loads `SAM("sam2.1_b.pt")` ONCE across ALL clips in the batch, extracts a
    pixel-exact foreground cutout for every discovered object track (primary +
    secondary), excludes semantic hand pixels, and immediately unloads SAM-2.
    """
    try:
        import gc
        import torch
        if not torch.cuda.is_available():
            return "passthrough"
        from ultralytics import SAM

        print(f"  [SAM-2] Loading sam2.1_b.pt ONCE for all clips...", flush=True)
        sam_model = SAM("sam2.1_b.pt")
        segmented_count = 0

        for st in states:
            mp4 = st["mp4"]
            tracks = st.get("tracks") or []
            if not tracks:
                continue
            cap = cv2.VideoCapture(mp4)
            if not cap.isOpened():
                continue
            for tr in tracks[:4]:
                bb = getattr(tr, "best_bbox", None)
                if not bb or len(bb) != 4:
                    continue
                x0, y0, x1, y1 = [int(round(v)) for v in bb]
                if (x1 - x0) < 16 or (y1 - y0) < 16:
                    continue
                f_idx = int(getattr(tr, "best_frame_idx", tr.frame_appear))
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_idx))
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                h, w = bgr.shape[:2]
                res = sam_model.predict(bgr, bboxes=[[x0, y0, x1, y1]], verbose=False)
                if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                    m_arr = res[0].masks.data[0].cpu().numpy().astype(np.float32)
                    mask_bin = (cv2.resize(m_arr, (w, h)) > 0.5).astype(np.uint8)
                    if has_hands:
                        hand_m, _ = compute_semantic_hand_mask(bgr, has_hands=True)
                        mask_bin = np.where(hand_m > 0, 0, mask_bin).astype(np.uint8)
                    ys, xs = np.where(mask_bin > 0)
                    if len(xs) >= 100:
                        cx0, cx1 = max(0, int(xs.min()) - 6), min(w, int(xs.max()) + 6)
                        cy0, cy1 = max(0, int(ys.min()) - 6), min(h, int(ys.max()) + 6)
                        rgb_crop = cv2.cvtColor(bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
                        alpha_crop = (mask_bin[cy0:cy1, cx0:cx1] > 0).astype(np.uint8) * 255
                        rgba_cut = np.dstack([rgb_crop, alpha_crop])
                        if tr.harvested_views:
                            tr.harvested_views[0].crop_rgba = rgba_cut
                        else:
                            tr.harvested_views.append(ObjectObservation(
                                f_idx, round(f_idx / max(st["fps"], 1.0), 3),
                                (cx0 / w, cy0 / h, cx1 / w, cy1 / h),
                                ((cx1 - cx0) * (cy1 - cy0)) / float(w * h),
                                (cx1 - cx0) / max(1.0, float(cy1 - cy0)),
                                150.0, 0.0, "RH" if has_hands else "NONE", 1.0, crop_rgba=rgba_cut,
                            ))
                        segmented_count += 1
            cap.release()

        del sam_model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [SAM-2] Segmented {segmented_count} clean object cutout(s) and unloaded SAM-2.", flush=True)
        return "sam2.1_b"
    except Exception as e:
        print(f"  [!] SAM-2 batch segmentation skipped ({e}), falling back to BiRefNet.", flush=True)
        return "fallback"


def process_video_shots(
    mp4_paths: List[str],
    out_dir: str,
    has_hands: bool = True,
    use_gpu: bool = False,
    object_3d_plugin: str = "hunyuan3d",
    bundle_zip_path: str = "",
    cache_dir: str = "",
    force_recompute: bool = False,
    reuse_3d_meshes: bool = False,
) -> Dict:
    """
    Runs Opsis extraction across one or more 0-cut shots using **Semantic-First
    Staged Batch GPU Execution** (1 GPU model loaded at a time, 1× per batch):
      - Pass 1: Florence-2 semantic multi-object discovery (GPU 1× -> unload) [CPU fallback: OpenCV]
      - Pass 2: SAM-2.1 pixel-exact object segmentation (GPU 1× -> unload) [fallback: BiRefNet]
      - Pass 3: Depth-Pro multi-keyframe per-object metric depth (GPU 1× -> unload)
      - Pass 4: VGGT-1B multi-view orbit pose inversion (GPU 1× -> unload)
      - Pass 5: Multi-View 2×2 Gemini Vision ID + Semantic Deduplication + Global Scale Graph (API/CPU)
      - Pass 6: Hunyuan3D-2mini/2mv across ALL objects (primary + secondary!) in 1 pass + pyfqmr + CoACD (GPU 1× -> unload)
      - Pass 7: DINOv2 Cross-Cut Multimodal Re-ID (GPU 1× -> unload) + Studio bundle & Cache
    """
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(CLIPS_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    t0 = time.time()

    # ── PASS 1: SHA-256 cache check + Florence-2 Semantic Discovery FIRST (loaded ONCE -> unload) ──
    print(f"[BATCH PASS 1/7] Semantic Multi-Object Discovery (Florence-2 first) across {len(mp4_paths)} clip(s)...", flush=True)
    states: List[Dict] = []
    cached_results: List[Dict] = []
    for mp4 in mp4_paths:
        clip_id = os.path.splitext(os.path.basename(mp4))[0]
        fp = compute_opsis_fingerprint(has_hands=has_hands, use_gpu=use_gpu, object_3d_plugin=object_3d_plugin, mp4_path=mp4)
        if not force_recompute and cache_dir:
            hit = _restore_opsis_clip_cache(clip_id, fp, cache_dir)
            if hit is not None:
                print(f"[CACHE HIT] {clip_id} clean (fp={fp}) — restored in 0.1s!", flush=True)
                cached_results.append({
                    "clip_id": clip_id,
                    "trajectory_path": os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json"),
                    "obj_url": hit.get("obj_url", ""),
                    "mesh_solver": hit.get("mesh_solver", "cached"),
                    "num_objects": int(hit.get("num_objects", 0)),
                    "cache_hit": True,
                })
                continue

        cap = cv2.VideoCapture(mp4)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap.release()
        dur_sec = round(n_frames / max(fps, 1.0), 2)
        fx, fy, cx, cy = estimate_youtube_camera_intrinsics(w, h)

        tracks: List[ObjectTrack] = []
        video_ctx = _resolve_video_title_context(clip_id)
        discovery_backend = "gemini_vision_grounded"
        g_ident = VisualObjectIdentifier()
        p1_fp = _compute_pass1_fingerprint(mp4, video_ctx)
        cached_g_objs = None if force_recompute else _load_pass1_gemini_cache(clip_id, p1_fp, cache_dir)
        if cached_g_objs:
            print(f"  [PASS-1 CACHE HIT] {clip_id}: restored {len(cached_g_objs)} Gemini-1FPS object(s) (0 API calls)", flush=True)
            tracks = _convert_grounded_dicts_to_tracks(cached_g_objs, w, h, fps, has_hands, max_objects=8)
        elif g_ident.gemini_api_key:
            g_objs = g_ident.discover_scene_objects_gemini_vision(mp4, video_title_context=video_ctx, sample_fps=1.0)
            if g_objs:
                _save_pass1_gemini_cache(clip_id, p1_fp, g_objs, cache_dir)
                tracks = _convert_grounded_dicts_to_tracks(g_objs, w, h, fps, has_hands, max_objects=8)
        if not tracks and use_gpu:
            discovery_backend = "florence2_first"
            tracks, _ = _discover_tracks_florence2_first(mp4, w, h, fps, dur_sec, has_hands=has_hands, max_objects=6)
        if not tracks:
            discovery_backend = "opencv_fallback"
            tracks = discover_scene_object_tracks(
                video_path=mp4, rh_2d_seq=None, lh_2d_seq=None,
                sample_interval_sec=1.0, max_objects=6, has_hands=has_hands, use_gpu=False,
            )
        print(
            f"[OPSIS] {clip_id} ({discovery_backend}): discovered {len(tracks)} track(s): "
            + ", ".join(f"{t.label}[f={t.frame_appear}..{t.frame_disappear}, views={len(t.harvested_views)}]" for t in tracks),
            flush=True,
        )
        states.append({
            "mp4": mp4, "clip_id": clip_id, "fp": fp, "w": w, "h": h, "fps": fps,
            "n_frames": n_frames, "dur_sec": dur_sec, "video_ctx": video_ctx,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "z_ref_mm": 750.0,
            "per_obj_depths": {}, "tracks": tracks, "discovery_backend": discovery_backend,
            "seg_backend": "passthrough", "track_mv_geom": {}, "primary_mv_geom_obj": None,
        })
    if use_gpu:
        unload_florence2()

    # ── PASS 2 (GPU Model 2 — Continuous Frame-by-Frame SAM-2.1 Video + LK Optical Flow Tracker) ──
    if states:
        print(f"[BATCH PASS 2/7] Continuous frame-by-frame tracking ({'SAM-2.1 Video + LK' if use_gpu else 'LK Optical Flow'}) across {len(states)} clip(s)...", flush=True)
        from opsis.video_tracker import track_batch_continuously
        track_batch_continuously(states, has_hands=has_hands, use_gpu=use_gpu)

    # ── PASS 3 (GPU Model 3 — Depth-Pro, loaded ONCE for all clips) ──
    if use_gpu and states:
        print(f"[BATCH PASS 3/7] Depth-Pro per-object metric depth across {len(states)} clip(s)...", flush=True)
        from opsis.grounded_sam2_detector import estimate_per_object_metric_depths
        for st in states:
            if st["tracks"]:
                try:
                    tb_map = {tr.track_id: {o.frame_idx: o.bbox_norm for o in (tr.observations or [])} for tr in st["tracks"]}
                    dp = estimate_per_object_metric_depths(st["mp4"], tb_map, device="cuda", max_keyframes=3)
                    if dp is not None:
                        st["fx"], st["fy"], st["cx"], st["cy"], st["z_ref_mm"], st["per_obj_depths"] = dp
                except Exception as e:
                    print(f"  [!] DepthPro skipped for {st['clip_id']} ({e})", flush=True)
        unload_depth_pro()

    # ── PASS 4 (GPU Model 4 — VGGT-1B, loaded ONCE for all clips) ──
    if states:
        print(f"[BATCH PASS 4/7] Multi-View Orbit Inversion across {len(states)} clip(s)...", flush=True)
        for st in states:
            for idx_t, tr in enumerate(st["tracks"]):
                t_crops = [v.crop_rgba for v in (tr.harvested_views or []) if v.crop_rgba is not None]
                mv_res = estimate_multiview_orbit_geometry(t_crops, use_gpu=(use_gpu and idx_t == 0), focal_px=st["fx"])
                st["track_mv_geom"][tr.track_id] = mv_res.to_dict()
                if idx_t == 0:
                    st["primary_mv_geom_obj"] = mv_res
        if use_gpu:
            unload_multiview_models()

    # ── PASS 5 (API/CPU — Multi-View VLM ID + Semantic Deduplication + Global Relative Metric Scale Graph) ──
    if states:
        print(f"[BATCH PASS 5/7] Multi-View VLM Identification, Deduplication & Global Scale Graph...", flush=True)
        identifier = VisualObjectIdentifier()
        resolver = PhysicalSpecResolver(allow_web_lookup=True)
        palette = ["#38bdf8", "#a78bfa", "#f59e0b", "#34d399", "#f472b6", "#60a5fa"]

        for st in states:
            cid = st["clip_id"]
            # Identify & deduplicate ALL discovered tracks by semantic family BEFORE 3D generation
            dedup_items: List[Dict] = []
            seen_fams: Dict[str, Dict] = {}

            for idx_t, tr in enumerate(st["tracks"]):
                crops = [v.crop_rgba for v in (tr.harvested_views or []) if v.crop_rgba is not None]
                # Reuse Gemini-grounded full-frame name/dims directly when Pass 1 already identified this track!
                if getattr(tr, "vlm_provider", "") == "gemini_vision_grounded" and getattr(tr, "vlm_dims_mm", None):
                    vm_i = {
                        "identified_name": tr.label,
                        "provider": "gemini_vision_grounded",
                        "gemini_model": getattr(tr, "gemini_model", "") or os.environ.get("GEMINI_MODEL", "") or "gemini-3.5-flash-lite",
                        "confidence": 0.90,
                        "estimated_dims_mm": list(tr.vlm_dims_mm),
                        "estimated_mass_g": tr.vlm_mass_g,
                    }
                    v_name = tr.label
                    v_dims = list(tr.vlm_dims_mm)
                    v_mass = tr.vlm_mass_g
                else:
                    ctx_hint = st.get("video_ctx") or tr.label or cid
                    v_res = (
                        identifier.identify_from_multiview_crops(crops, hint_label=ctx_hint, allow_web_lookup=True)
                        if crops else None
                    )
                    if v_res is None and idx_t == 0:
                        v_res = identifier.identify_and_ground(video_path=st["mp4"], hint_label=ctx_hint, allow_web_lookup=True)
                    vm_i = (v_res or {}).get("visual_match") or {}
                    v_name = vm_i.get("identified_name") if vm_i.get("provider") not in (None, "catalog_fallback") else (tr.label or cid)
                    if str(v_name).strip().lower() in ("unknown object", "unknown", "none", ""):
                        v_name = tr.label or cid
                    v_dims = vm_i.get("estimated_dims_mm")
                    v_mass = vm_i.get("estimated_mass_g")
                spec_i = resolver.resolve(v_name, visual_dims_mm=v_dims)
                use_vlm_dims = bool(v_dims and len(v_dims) == 3 and ("vlm_dims" in spec_i.source or spec_i.source == "volumetric_density_estimate"))
                dims_i = list(v_dims) if use_vlm_dims else list(spec_i.dims_mm)
                mass_i = float(v_mass) if (v_mass and use_vlm_dims) else float(spec_i.mass_g)
                scale_src_i = f"gemini_vlm_dims+{spec_i.source}" if use_vlm_dims else spec_i.source

                fam = _semantic_object_family(v_name)
                if fam in seen_fams:
                    ex = seen_fams[fam]
                    ex["track"].frame_appear = min(ex["track"].frame_appear, tr.frame_appear)
                    ex["track"].frame_disappear = max(ex["track"].frame_disappear, tr.frame_disappear)
                    ex["track"].t_appear_sec = round(ex["track"].frame_appear / max(st["fps"], 1.0), 2)
                    ex["track"].t_disappear_sec = round(ex["track"].frame_disappear / max(st["fps"], 1.0), 2)
                    if len(crops) > len(ex["crops"]):
                        ex["crops"] = crops
                    continue

                tr.label = v_name
                item = {
                    "track": tr, "crops": crops, "vm": vm_i, "spec": spec_i,
                    "name": v_name, "dims": dims_i, "mass_g": mass_i,
                    "scale_source": scale_src_i,
                    "vlm_confidence": float(vm_i.get("confidence", 0.75)) if isinstance(vm_i, dict) else 0.70,
                    "color_hex": palette[len(dedup_items) % len(palette)],
                    "obj_url": "", "mesh_solver": "None (CPU discovery)",
                    "collision_obj_path": None,
                }
                dedup_items.append(item)
                seen_fams[fam] = item

            # Fallback if clip had 0 tracks
            if not dedup_items:
                v_res = identifier.identify_and_ground(video_path=st["mp4"], hint_label=st.get("video_ctx") or cid, allow_web_lookup=True)
                vm0 = (v_res or {}).get("visual_match") or {}
                spec0 = resolver.resolve(vm0.get("identified_name") or cid, visual_dims_mm=vm0.get("estimated_dims_mm"))
                st.update({
                    "dedup_items": [], "primary_tr": None, "primary_crops": [],
                    "vm": vm0, "spec": spec0, "dims": list(spec0.dims_mm), "mass_g": float(spec0.mass_g),
                    "scale_graph_audit": {"num_nodes": 0, "num_pairwise_edges": 0},
                    "obj_url_out": "", "out_obj": os.path.join(MODELS_DIR, f"{cid}_workpiece.obj"),
                    "collision_obj_path": None, "mesh_solver_used": "None (0 tracks)",
                })
                continue

            # Global Relative Metric Scale Graph across ALL objects (never override VLM/Web product dims with a synthetic pseudo-hand)
            scale_nodes: List[ScaleNodeInput] = []
            for idx_d, it in enumerate(dedup_items):
                tr = it["track"]
                bboxes_by_frame = {obs.frame_idx: obs.bbox_norm for obs in (tr.observations or [])}
                mv_ar = (st["track_mv_geom"].get(tr.track_id) or {}).get("estimated_aspect_ratios")
                prior_conf = max(0.85 if idx_d == 0 else 0.75, float(it.get("vlm_confidence", 0.75)))
                scale_nodes.append(ScaleNodeInput(
                    object_id=tr.track_id,
                    prior_dims_mm=it["dims"],
                    prior_source=it["scale_source"],
                    prior_confidence=prior_conf,
                    frame_bboxes_norm=bboxes_by_frame,
                    median_depth_mm=st["per_obj_depths"].get(tr.track_id),
                    multiview_aspect_ratios=mv_ar,
                ))
            solved_scales, scale_graph_audit = solve_scene_relative_scales(
                scale_nodes, img_w=st["w"], img_h=st["h"], fx=st["fx"], z_ref_mm=st["z_ref_mm"] * 0.68
            )
            for it in dedup_items:
                tid = it["track"].track_id
                if tid in solved_scales:
                    it["dims"] = solved_scales[tid]
                    it["track"].dims_mm = solved_scales[tid]

            p0 = dedup_items[0]
            st.update({
                "dedup_items": dedup_items,
                "tracks": [it["track"] for it in dedup_items],
                "primary_tr": p0["track"], "primary_crops": p0["crops"],
                "vm": p0["vm"], "spec": p0["spec"], "dims": p0["dims"], "mass_g": p0["mass_g"],
                "scale_graph_audit": scale_graph_audit,
                "obj_url_out": "", "out_obj": os.path.join(MODELS_DIR, f"{cid}_workpiece.obj"),
                "collision_obj_path": None, "mesh_solver_used": "None (CPU discovery)",
            })
            print(f"  [ID+SCALE] {cid}: " + ", ".join(f"{it['name']} ({it['dims']} mm)" for it in dedup_items), flush=True)

    # ── PASS 6 (GPU Model 5 — Run duo / all_models / Hunyuan3D / Gemini 3D across ALL objects in 1 PASS!) ──
    if (use_gpu or object_3d_plugin in ("gemini3d", "hybrid", "compare", "duo", "all_models")) and states:
        print(f"[BATCH PASS 6/7] Single-pass 3D Reconstruction ({object_3d_plugin}) for ALL primary & secondary objects...", flush=True)
        from opsis.object_3d_plugins import get_last_variant_scores, reconstruct_batch_all_models, reconstruct_object_3d_multiview

        # Gather all pending reconstruction jobs across all clips first
        from opsis.object_library import CanonicalObjectLibrary
        obj_library = CanonicalObjectLibrary()
        pending_jobs: List[Dict] = []
        for st in states:
            cid = st["clip_id"]
            for idx_d, it in enumerate((st.get("dedup_items") or [])[:4]):
                is_primary = (idx_d == 0)
                mesh_suffix = "workpiece" if is_primary else f"obj{idx_d}"
                out_obj_p = os.path.join(MODELS_DIR, f"{cid}_{mesh_suffix}.obj")
                rel_url = f"/data/models/{os.path.basename(out_obj_p)}"
                if reuse_3d_meshes:
                    reused = _restore_cached_3d_mesh(cid, cache_dir, suffix=mesh_suffix)
                    if reused:
                        it["obj_url"] = rel_url
                        it["mesh_solver"] = "cached_3d_mesh (--reuse-3d-meshes)"
                        if is_primary:
                            st["obj_url_out"] = rel_url
                            st["mesh_solver_used"] = it["mesh_solver"]
                        continue
                # Phase 8 Branch (2): Reuse canonical 3D object from cross-video library if already known
                if not force_recompute and not getattr(process_video_shots, "_force_reconstruct", False):
                    lib_hit = obj_library.lookup_object(it["name"], dims_mm=it["dims"])
                    if lib_hit is not None:
                        copied = obj_library.copy_canonical_mesh_to(lib_hit, out_obj_p)
                        if copied and os.path.isfile(out_obj_p):
                            it["obj_url"] = rel_url
                            it["mesh_solver"] = f"canonical_library ({lib_hit['object_key']})"
                            if is_primary:
                                st["obj_url_out"] = rel_url
                                st["mesh_solver_used"] = it["mesh_solver"]
                            print(f"  [LIBRARY HIT] '{it['name']}' -> reused canonical 3D mesh '{lib_hit['object_key']}' (0 GPU work)", flush=True)
                            continue
                if not it["crops"]:
                    continue
                ordered_crops = (
                    order_crops_for_six_face_baking(it["crops"], st["primary_mv_geom_obj"])
                    if (is_primary and st["primary_mv_geom_obj"] is not None) else it["crops"]
                )
                valid_ordered = [c for c in ordered_crops if c is not None] or it["crops"]
                pending_jobs.append({
                    "st": st,
                    "cid": cid,
                    "it": it,
                    "is_primary": is_primary,
                    "mesh_suffix": mesh_suffix,
                    "out_obj_path": out_obj_p,
                    "rel_url": rel_url,
                    "crops_rgba": valid_ordered,
                    "target_dims_mm": it["dims"],
                    "object_name": it["name"],
                })

        # In `duo` (default fast mode: Hunyuan3D + TripoSG, one as fallback/competitor to the other)
        # or `all_models` (full 7-model benchmark), run MODEL-BY-MODEL across all objects so only ONE
        # GPU model occupies CPU/GPU RAM at a time (prevents Colab 12.7 GB CPU RAM SIGKILL OOM!).
        batch_results: Dict[str, Tuple[Optional[str], str]] = {}
        if object_3d_plugin in ("duo", "all_models") and pending_jobs:
            enabled = ["hunyuan3d", "triposg"] if object_3d_plugin == "duo" else None
            batch_results = reconstruct_batch_all_models(
                pending_jobs,
                cache_dir=cache_dir,
                force_recompute=force_recompute,
                enabled_models=enabled,
            )

        for job in pending_jobs:
            st, cid, it = job["st"], job["cid"], job["it"]
            is_primary, mesh_suffix = job["is_primary"], job["mesh_suffix"]
            out_obj_p, rel_url, valid_ordered = job["out_obj_path"], job["rel_url"], job["crops_rgba"]
            try:
                if object_3d_plugin in ("duo", "all_models"):
                    built_obj, backend_used = batch_results.get(out_obj_p, (None, "failed"))
                else:
                    built_obj, backend_used = reconstruct_object_3d_multiview(
                        crops_rgba=valid_ordered,
                        target_dims_mm=it["dims"],
                        out_obj_path=out_obj_p,
                        object_name=it["name"],
                        plugin_mode=object_3d_plugin,
                        allow_silhouette_fallback=True,
                    )
                it["mesh_solver"] = backend_used or object_3d_plugin
                if built_obj and os.path.isfile(out_obj_p):
                    bake_multiview_texture_onto_obj(out_obj_p, valid_ordered, it["dims"], out_obj_path=out_obj_p)
                    mv_tag = st["primary_mv_geom_obj"].backend if (is_primary and st["primary_mv_geom_obj"]) else "sam2"
                    it["mesh_solver"] = f"{it['mesh_solver']} + {mv_tag} 6-Face Bake ({len(it['crops'])} views)"
                    it["obj_url"] = rel_url
                    it["mesh_variants_scored"] = get_last_variant_scores(out_obj_p)
                    it["collision_obj_path"] = export_coacd_collision_parts(out_obj_p)
                    _save_cached_3d_mesh(cid, cache_dir, suffix=mesh_suffix)
                    try:
                        _vs = it.get("mesh_variants_scored") or []
                        _qa = float(_vs[0].get("score", 0.75)) if _vs else 0.75
                        obj_library.register_object(
                            name=it["name"],
                            obj_path=out_obj_p,
                            dims_mm=it["dims"],
                            mass_g=float(it.get("mass_g", 100.0)),
                            material=getattr(it.get("spec"), "material", "rigid"),
                            mesh_solver=it["mesh_solver"],
                            qa_score=_qa,
                            gemini_model=str((it.get("vm") or {}).get("gemini_model") or ""),
                            clip_id=cid,
                            role="workpiece" if is_primary else "tool",
                            frame_appear=int(getattr(it.get("track"), "frame_appear", 0)),
                            frame_disappear=int(getattr(it.get("track"), "frame_disappear", 0)),
                            collision_obj_path=it.get("collision_obj_path"),
                            force_upgrade=bool(getattr(process_video_shots, "_force_reconstruct", False)),
                        )
                    except Exception:
                        pass
                    if is_primary:
                        st["obj_url_out"] = rel_url
                        st["mesh_solver_used"] = it["mesh_solver"]
                        st["collision_obj_path"] = it["collision_obj_path"]
            except Exception as e:
                print(f"  [!] 3D reconstruction failed for {cid}/{it['name']}: {e}", flush=True)
        try:
            from opsis.object_3d_plugins import get_plugin_failure_summary
            _fails = get_plugin_failure_summary()
            if _fails:
                print("[ALL-3D PLUGIN STATUS] Skipped plugins:", flush=True)
                for _k, _err in _fails.items():
                    print(f"  - {_k}: {_err}", flush=True)
            else:
                print("[ALL-3D PLUGIN STATUS] All enabled 3D plugins ran with 0 load failures!", flush=True)
        except Exception:
            pass
        try:
            obj_library.save()
        except Exception:
            pass
        unload_3d_plugins()

    # Assemble Studio JSON trajectories, real 3D Auto-QA, and save to Opsis_Clip_Cache
    shot_tracks: List[Dict] = []
    results: List[Dict] = []
    for st in states:
        cid = st["clip_id"]
        fps, n_frames, w, h = st["fps"], st["n_frames"], st["w"], st["h"]
        fx, fy, cx, cy, z_ref_mm = st["fx"], st["fy"], st["cx"], st["cy"], st["z_ref_mm"]
        primary_tr = st["primary_tr"]
        spec, dims, mass_g, vm = st["spec"], st["dims"], st["mass_g"], st["vm"]

        # Compute ONE coherent metric scene depth plane (`z_scene_mm`) from the primary object's
        # known physical size vs its median 2D bounding-box span, gently regularized with Depth-Pro.
        # This prevents noisy monocular per-object depth biases (e.g., 550mm vs 790mm vs 180mm)
        # from pulling co-planar interacting objects (like a key approaching a padlock) out of phase.
        z_primary_raw = float(st["per_obj_depths"].get(primary_tr.track_id, z_ref_mm * 0.65)) if primary_tr else float(z_ref_mm * 0.65)
        z_scene_mm = float(np.clip(z_primary_raw, 220.0, 1100.0))
        if primary_tr is not None:
            p_bb = getattr(primary_tr, "frame_bboxes_norm", None) or {}
            p_spans = [
                max((b[2] - b[0]) * w, (b[3] - b[1]) * h)
                for b in p_bb.values()
                if b and len(b) == 4 and (b[2] - b[0]) > 0.01
            ]
            if p_spans and dims:
                med_span_px = float(np.median(p_spans))
                real_span_mm = float(max(dims[0], dims[2], 25.0))
                z_pinhole = float(np.clip(fx * real_span_mm / max(med_span_px, 12.0), 220.0, 1100.0))
                z_scene_mm = float(0.65 * z_pinhole + 0.35 * z_scene_mm)

        def _build_dense_track_6dof(
            tr_obj: Optional[ObjectTrack],
            z_raw_mm: float,
            ref_bb_map: Optional[Dict[int, List[float]]] = None,
            ref_pos_map: Optional[Dict[int, List[float]]] = None,
        ) -> Tuple[List[Dict], Dict[int, List[float]], Dict[int, List[float]], Dict[int, List[float]]]:
            """
            Builds camera-consistent per-frame 6-DoF pose (`pos`, `quat`, `bbox_2d`, `visible`):
              - Anchors base depth to the shared scene depth plane `z_scene_mm` with a small clamped
                relative Depth-Pro offset (±15%) so co-planar objects stay in the same 3D space.
              - Modulates per-frame depth smoothly from the object's 2D bbox span ratio (bringing an
                object closer to the camera moves it closer in 3D).
              - Converges Z toward the primary object whenever their 2D bboxes overlap/touch so
                interacting objects (e.g., key entering padlock) meet accurately in 3D.
            """
            dense_bb = getattr(tr_obj, "frame_bboxes_norm", None) or {}
            dense_ang = getattr(tr_obj, "frame_angles_deg", None) or {}
            if not dense_bb and tr_obj and tr_obj.observations:
                dense_bb = {int(o.frame_idx): o.bbox_norm for o in tr_obj.observations if o.bbox_norm}

            # Relative depth offset clamped to ±15% of the shared scene depth plane
            rel_ratio = float(np.clip(z_raw_mm / max(z_primary_raw, 1.0), 0.85, 1.15))
            z_base_mm = float(z_scene_mm * rel_ratio)

            spans = [
                max((b[2] - b[0]) * w, (b[3] - b[1]) * h)
                for b in dense_bb.values()
                if b and len(b) == 4 and (b[2] - b[0]) > 0.01
            ]
            med_span = float(np.median(spans)) if spans else 0.0

            pos_map: Dict[int, List[float]] = {}
            quat_map: Dict[int, List[float]] = {}
            bb_map: Dict[int, List[float]] = {}
            traj_list: List[Dict] = []
            z_smooth = z_base_mm
            for f_i in range(n_frames):
                bb_n = dense_bb.get(f_i)
                if bb_n is not None:
                    u_px = 0.5 * (bb_n[0] + bb_n[2]) * w
                    v_px = 0.5 * (bb_n[1] + bb_n[3]) * h
                    z_target = z_base_mm
                    if med_span > 12.0:
                        span_i = max((bb_n[2] - bb_n[0]) * w, (bb_n[3] - bb_n[1]) * h, 12.0)
                        scale_ratio = float(np.clip(med_span / span_i, 0.72, 1.38))
                        z_target = z_base_mm * (0.55 + 0.45 * scale_ratio)
                    # If this secondary object's 2D bbox is close to or overlaps the primary object,
                    # smoothly pull its Z onto the primary object's depth plane for accurate contact.
                    if ref_bb_map and ref_pos_map and f_i in ref_bb_map and f_i in ref_pos_map:
                        rb = ref_bb_map[f_i]
                        dx_gap = max(0.0, max(bb_n[0] - rb[2], rb[0] - bb_n[2]))
                        dy_gap = max(0.0, max(bb_n[1] - rb[3], rb[1] - bb_n[3]))
                        gap_2d = float(np.hypot(dx_gap, dy_gap))
                        same_table = abs(float(bb_n[3]) - float(rb[3])) < 0.06
                        if gap_2d < 0.12 or same_table:
                            pull = 0.85 if gap_2d < 0.04 else (0.55 if gap_2d < 0.12 else 0.65)
                            z_target = (1.0 - pull) * z_target + pull * float(ref_pos_map[f_i][2])
                    z_smooth = 0.25 * z_target + 0.75 * z_smooth if pos_map else z_target
                    pos_i = [
                        round((u_px - cx) * z_smooth / max(fx, 1.0), 2),
                        round(-(v_px - cy) * z_smooth / max(fy, 1.0), 2),
                        round(z_smooth, 2),
                    ]
                    ang_rad = float(np.radians(dense_ang.get(f_i, 0.0)))
                    quat_i = [0.0, 0.0, round(float(np.sin(0.5 * ang_rad)), 5), round(float(np.cos(0.5 * ang_rad)), 5)]
                    bb_list = [round(float(bb_n[0]), 4), round(float(bb_n[1]), 4), round(float(bb_n[2]), 4), round(float(bb_n[3]), 4)]
                    pos_map[f_i] = pos_i
                    quat_map[f_i] = quat_i
                    bb_map[f_i] = bb_list
                    traj_list.append({"pos": pos_i, "quat": quat_i, "bbox_2d": bb_list, "visible": True})
                else:
                    traj_list.append({"visible": False})
            return traj_list, pos_map, quat_map, bb_map

        scene_objects_full = []
        primary_pos_map: Dict[int, List[float]] = {}
        primary_quat_map: Dict[int, List[float]] = {}
        primary_bb_map: Dict[int, List[float]] = {}
        for idx_d, it in enumerate(st.get("dedup_items") or []):
            tr = it["track"]
            z_tr = float(st["per_obj_depths"].get(tr.track_id, z_scene_mm))
            traj_6dof, p_map, q_map, b_map = _build_dense_track_6dof(
                tr,
                z_tr,
                ref_bb_map=None if idx_d == 0 else primary_bb_map,
                ref_pos_map=None if idx_d == 0 else primary_pos_map,
            )
            if idx_d == 0:
                primary_pos_map, primary_quat_map, primary_bb_map = p_map, q_map, b_map
            role, fn = infer_role_and_function(it["name"], default_role="workpiece" if idx_d == 0 else "tool")
            scene_objects_full.append({
                "object_id": f"obj_{idx_d}",
                "name": it["name"],
                "role": role,
                "function": fn,
                "held_by": tr.held_by,
                "t_appear_sec": tr.t_appear_sec,
                "t_disappear_sec": tr.t_disappear_sec,
                "frame_appear": int(tr.frame_appear),
                "frame_disappear": int(tr.frame_disappear),
                "mass_g": round(float(it["mass_g"]), 1),
                "dims_mm": [round(float(v), 1) for v in it["dims"]],
                "material": it["spec"].material,
                "min_grip_force_n": round(float(it["mass_g"]) * 0.00981 / max(it["spec"].friction_coeff, 0.15) * 1.5, 2),
                "provider": (it["vm"].get("provider") or "gemini_vision_grounded"),
                "gemini_model": (it["vm"].get("gemini_model") or getattr(tr, "gemini_model", "") or os.environ.get("GEMINI_MODEL", "") or "gemini-3.5-flash-lite"),
                "gemini_3d_model": os.environ.get("GEMINI_3D_MODEL", "gemini-3.5-flash") if "gemini3d" in str(it["mesh_solver"]).lower() else None,
                "confidence": round(float(it["vm"].get("confidence", 0.78)), 3),
                "obj_url": it["obj_url"] or None,
                "mesh_variants_scored": it.get("mesh_variants_scored") or [],
                "mesh_solver": it["mesh_solver"],
                "color_hex": it["color_hex"],
                "intervals": getattr(tr, "intervals", []),
                "multi_angle_count": len(it["crops"]),
                "best_bbox": getattr(tr, "best_bbox", None),
                "best_frame_idx": int(getattr(tr, "best_frame_idx", tr.frame_appear)),
                "trajectory_6dof": traj_6dof,
            })

        z_obj_mm = float(st["per_obj_depths"].get(primary_tr.track_id, z_ref_mm * 0.65)) if primary_tr else float(z_ref_mm * 0.65)
        sorted_kfs = sorted(primary_pos_map.keys())
        frames = []
        for i in range(n_frames):
            if i in primary_pos_map:
                pos_i = primary_pos_map[i]
                quat_i = primary_quat_map[i]
            elif not sorted_kfs:
                pos_i = [0.0, 0.0, round(z_obj_mm, 2)]
                quat_i = [0.0, 0.0, 0.0, 1.0]
            elif i <= sorted_kfs[0]:
                pos_i = primary_pos_map[sorted_kfs[0]]
                quat_i = primary_quat_map[sorted_kfs[0]]
            elif i >= sorted_kfs[-1]:
                pos_i = primary_pos_map[sorted_kfs[-1]]
                quat_i = primary_quat_map[sorted_kfs[-1]]
            else:
                lo = max(k for k in sorted_kfs if k <= i)
                hi = min(k for k in sorted_kfs if k >= i)
                alpha_t = (i - lo) / float(max(1, hi - lo))
                pos_i = [round((1.0 - alpha_t) * primary_pos_map[lo][k] + alpha_t * primary_pos_map[hi][k], 2) for k in range(3)]
                quat_i = primary_quat_map[lo]
            fr_rec = {
                "t": round(i / max(fps, 1.0), 4),
                "workpiece_pos": pos_i,
                "workpiece_quat": quat_i,
            }
            if i in primary_bb_map:
                fr_rec["wp_bbox_2d"] = primary_bb_map[i]
            frames.append(fr_rec)

        yield_audit = audit_reconstructed_object_3d(
            obj_path=st["out_obj"] if (st["obj_url_out"] and os.path.isfile(st["out_obj"])) else None,
            target_dims_mm=dims,
            multiview_coverage=st["primary_mv_geom_obj"].coverage_score if st["primary_mv_geom_obj"] else 0.0,
            reference_crop_rgba=st["primary_crops"][0] if st["primary_crops"] else None,
            vlm_dims_mm=vm.get("estimated_dims_mm") if isinstance(vm, dict) else None,
        )
        traj = {
            "clip_id": cid, "engine": "Opsis", "has_hands": has_hands, "youtube_url": "",
            "fps": round(fps, 2), "workpiece_name": spec.name,
            "workpiece_dims_mm": {"width": dims[0], "depth": dims[1], "height": dims[2]},
            "workpiece_physics": {"estimated_mass_g": round(mass_g, 1)},
            "camera_intrinsics": {"fx": round(fx, 2), "fy": round(fy, 2), "cx": round(cx, 2), "cy": round(cy, 2)},
            "camera_three": {"position": [0.0, 0.0, round(z_ref_mm, 1)], "target": [0.0, 0.0, 0.0], "fov_y_deg": 42.0},
            "visual_object_id": vm if vm else None, "physical_spec": spec.to_dict(),
            "multiview_geometry": st["track_mv_geom"], "scale_graph_audit": st["scale_graph_audit"],
            "sota_bricks_used": {
                "execution_mode": "staged_batch_load_once",
                "segmentation_matting": st["seg_backend"],
                "multiview_inversion": st["primary_mv_geom_obj"].backend if st["primary_mv_geom_obj"] else "single_view",
                "metric_scale_graph": "log_linear_covisibility_wls",
                "per_object_depth": "depth_pro_multi_kf" if st["per_obj_depths"] else "pinhole_reference",
                "mesh_3d_solver": st["mesh_solver_used"],
                "collision_coacd": os.path.basename(st["collision_obj_path"]) if st["collision_obj_path"] else None,
                "hoi_contact_refiner": "easyhoi_hold_contact_sdf (available)" if has_hands else "disabled (no_hands)",
            },
            "scene_objects": scene_objects_full, "obj_url": st["obj_url_out"] or None,
            "yield_audit": yield_audit, "frames": frames,
        }
        traj_path = os.path.join(PROCESSED_DIR, f"{cid}_trajectory.json")
        with open(traj_path, "w", encoding="utf-8") as f:
            json.dump(traj, f)

        meta_path = os.path.join(CLIPS_DIR, f"{cid}.json")
        meta_obj = {
            "id": cid, "clip_id": cid, "video_url": f"/data/clips/{os.path.basename(st['mp4'])}",
            "source_url": "", "workpiece": spec.name, "has_hands": has_hands,
            "duration_sec": st["dur_sec"], "fps": round(fps, 2), "total_frames": n_frames,
            "obj_url": st["obj_url_out"], "yield_audit": yield_audit,
        }
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta_obj, mf, indent=2)

        shot_tracks.append({"shot_id": cid, "mp4_path": st["mp4"], "tracks": st["tracks"]})
        res_entry = {
            "clip_id": cid, "trajectory_path": traj_path, "obj_url": st["obj_url_out"],
            "mesh_solver": st["mesh_solver_used"], "num_objects": len(scene_objects_full),
            "cache_hit": False,
        }
        results.append(res_entry)
        _save_opsis_clip_cache(cid, st["fp"], cache_dir, res_entry)
    results = cached_results + results
    if use_gpu:
        unload_florence2()
        try:
            obj_library.save()
        except Exception:
            pass
        unload_3d_plugins()

    # ── PASS 8 (GPU Model 6 — DINOv2 Cross-Cut Re-ID, loaded ONCE) ──
    print(f"[BATCH PASS 8/8] Cross-Cut Multimodal Re-ID across {len(states)} clip(s)...", flush=True)
    global_objects, reid_backend = reidentify_objects_multimodal(shot_tracks, use_gpu=use_gpu)
    if use_gpu:
        unload_dinov2()

    manifest = {
        "engine": "Opsis Video-to-3D-Object",
        "execution_mode": "staged_batch_load_once",
        "has_hands": has_hands,
        "object_3d_plugin": object_3d_plugin,
        "reid_backend": reid_backend,
        "num_shots": len(mp4_paths),
        "num_global_objects": len(global_objects),
        "elapsed_sec": round(time.time() - t0, 2),
        "shots": results,
        "objects": global_objects,
    }
    manifest_path = os.path.join(out_dir, "objects_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if bundle_zip_path:
        tmp_z = bundle_zip_path + ".tmp"
        with zipfile.ZipFile(tmp_z, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(manifest_path, "objects_manifest.json")
            for r in results:
                cid = r["clip_id"]
                rels = [
                    f"data/clips/{cid}.mp4",
                    f"data/clips/{cid}.json",
                    f"data/processed/{cid}_trajectory.json",
                ] + [
                    os.path.relpath(p, REPO_ROOT).replace("\\", "/")
                    for p in sorted(glob.glob(os.path.join(MODELS_DIR, f"{cid}_workpiece*")) + glob.glob(os.path.join(MODELS_DIR, f"{cid}_obj*")))
                ]
                for rel in rels:
                    ap = os.path.join(REPO_ROOT, rel)
                    if os.path.isfile(ap):
                        zf.write(ap, rel)
        os.replace(tmp_z, bundle_zip_path)
        manifest["bundle_zip"] = bundle_zip_path

    return manifest


def cmd_process(args: argparse.Namespace) -> int:
    raw_dir = os.path.join(REPO_ROOT, "data", "raw")
    os.makedirs(CLIPS_DIR, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    all_shots: List[str] = []
    for mp4 in args.mp4:
        if args.slice_cuts:
            slicer = AutomatedVideoSlicer(min_hand_ratio=0.55 if args.has_hands else 0.0)
            rep = slicer.scan_video(mp4)
            sliced = slicer.slice_candidate_shots(mp4, rep, CLIPS_DIR)
            all_shots.extend(sliced or [mp4])
        else:
            all_shots.append(mp4)

    for url in args.urls:
        rep = download_and_auto_slice_youtube(
            youtube_url=url,
            raw_dir=raw_dir,
            clips_dir=CLIPS_DIR,
            workpiece="Scene Object",
        )
        all_shots.extend(rep.extracted_clip_paths)

    if not all_shots:
        print("[ERROR] No video shots to process. Provide a YouTube URL or --mp4.", file=sys.stderr)
        return 2

    manifest = process_video_shots(
        all_shots,
        out_dir=args.out_dir,
        has_hands=args.has_hands,
        use_gpu=args.use_gpu,
        object_3d_plugin=args.object_3d_plugin,
        bundle_zip_path=args.bundle_zip,
        cache_dir="" if getattr(args, "no_cache", False) else args.cache_dir,
        force_recompute=args.force_recompute,
        reuse_3d_meshes=args.reuse_3d_meshes,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_export_praxis(args: argparse.Namespace) -> int:
    """Exports one or all Opsis processed clips into Praxis-ready object packs."""
    os.makedirs(args.out_dir, exist_ok=True)
    if args.clip_id:
        cids = list(args.clip_id)
    else:
        cids = [
            os.path.basename(p).replace("_trajectory.json", "")
            for p in sorted(glob.glob(os.path.join(PROCESSED_DIR, "*_trajectory.json")))
        ]
    exported = []
    for cid in cids:
        pack = export_praxis_object_pack(cid, REPO_ROOT, args.out_dir)
        if pack:
            exported.append({"clip_id": cid, "pack_dir": pack})
    print(json.dumps({"exported_count": len(exported), "out_dir": args.out_dir, "packs": exported}, indent=2))
    return 0


def cmd_library(args: argparse.Namespace) -> int:
    from opsis.object_library import CanonicalObjectLibrary

    lib = CanonicalObjectLibrary()
    if args.sync:
        stats = lib.sync_from_processed()
        print(json.dumps({"action": "sync", **stats}, indent=2))
        return 0
    if args.lookup:
        hit = lib.lookup_object(args.lookup)
        print(json.dumps({"query": args.lookup, "match": hit}, indent=2))
        return 0
    if args.export_zip:
        res = lib.export_object_zip_bytes(args.export_zip)
        if not res:
            print(f"[ERROR] Object key not found in library: {args.export_zip}", file=sys.stderr)
            return 2
        fname, data = res
        out_p = args.out or os.path.join(REPO_ROOT, fname)
        with open(out_p, "wb") as f:
            f.write(data)
        print(json.dumps({"exported": out_p, "bytes": len(data)}, indent=2))
        return 0
    items = lib.search(query=args.search or "", family=args.family or "")
    print(json.dumps({"count": len(items), "objects": items}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="opsis_cli", description="Opsis Headless Video-to-3D-Object Extractor")
    sub = p.add_subparsers(dest="command", required=True)
    p_proc = sub.add_parser("process", help="Extract 3D objects from YouTube URL(s) or local MP4(s)")
    p_proc.add_argument("urls", nargs="*", help="YouTube URLs")
    p_proc.add_argument("--mp4", action="append", default=[], help="Local MP4 video path (repeatable)")
    p_proc.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data", "processed", "opsis_out"), help="Output directory")
    p_proc.add_argument("--bundle-zip", default="", help="Optional output path for opsis_studio_bundle.zip")
    hands_grp = p_proc.add_mutually_exclusive_group()
    hands_grp.add_argument("--has-hands", dest="has_hands", action="store_true", help="Video contains hands (use 86mm palm ruler + skin masking)")
    hands_grp.add_argument("--no-hands", dest="has_hands", action="store_false", help="Hand-free video (skip hand masking & palm ruler)")
    p_proc.set_defaults(has_hands=True)
    p_proc.add_argument("--use-gpu", action="store_true", help="Enable GPU 3D reconstruction (Hunyuan3D-2mini / SF3D + SAM-2 + DepthPro)")
    p_proc.add_argument("--object-3d-plugin", default="duo", help="3D generator mode: duo (default: Hunyuan3D-2mini + TripoSG mutual fallback), all_models (full 7-model benchmark), hunyuan3d, triposg, sf3d, gemini3d, hybrid, compare, auto")
    p_proc.add_argument("--slice-cuts", action="store_true", help="Auto-slice local MP4 into 0-cut shots before object extraction")
    p_proc.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Persistent per-clip SHA-256 & stage cache directory (defaults to data/clip_cache; e.g. MyDrive/Opsis_Clip_Cache on Colab)")
    p_proc.add_argument("--no-cache", action="store_true", help="Disable persistent clip & stage caching for this run")
    p_proc.add_argument("--force-recompute", action="store_true", help="Ignore clip cache and recompute all clips from scratch")
    p_proc.add_argument("--force-reconstruct", action="store_true", help="Bypass canonical Object Library lookup and reconstruct 3D meshes to upgrade catalog quality")
    p_proc.add_argument("--reuse-3d-meshes", action="store_true", help="Reuse cached 3D meshes (primary + secondary) to skip Pass 6 when iterating on VLM/scale/Studio")
    p_proc.set_defaults(func=cmd_process)

    p_exp = sub.add_parser("export-praxis", help="Export Opsis 3D object packs ready for Praxis consumption")
    p_exp.add_argument("--clip-id", action="append", default=[], help="Specific clip_id(s) to export (defaults to all)")
    p_exp.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data", "processed", "praxis_packs"), help="Output pack directory")
    p_exp.set_defaults(func=cmd_export_praxis)

    p_lib = sub.add_parser("library", help="Manage or query the Phase 8 cross-video Canonical 3D Object Library")
    p_lib.add_argument("--sync", action="store_true", help="Index/sync all processed clips into data/object_library/catalog.json")
    p_lib.add_argument("--lookup", default="", help="Lookup a canonical 3D object by name (used by Praxis / external tools)")
    p_lib.add_argument("--search", default="", help="Search catalog entries by substring")
    p_lib.add_argument("--family", default="", help="Filter catalog entries by semantic family")
    p_lib.add_argument("--export-zip", default="", help="Export a self-contained Praxis-ready .zip pack for an object_key")
    p_lib.add_argument("--out", default="", help="Output path for --export-zip")
    p_lib.set_defaults(func=cmd_library)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
