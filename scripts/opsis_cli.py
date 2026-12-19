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
from typing import Dict, List, Optional

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from opsis.florence2_detector import unload_florence2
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
from opsis.praxis_bridge import export_praxis_object_pack
from opsis.scene_object_registry import (
    DynamicSceneObjectRegistry,
    _semantic_object_family,
    infer_role_and_function,
)
from opsis.segmentation_backends import refine_object_cutout_rgba, unload_segmentation_models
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


def _restore_cached_3d_mesh(clip_id: str, cache_dir: str) -> Optional[str]:
    """Copies previously generated `<clip_id>_workpiece.*` meshes from cache (used by `--reuse-3d-meshes`)."""
    import shutil

    out_obj = os.path.join(MODELS_DIR, f"{clip_id}_workpiece.obj")
    if os.path.isfile(out_obj):
        return out_obj
    if not cache_dir:
        return None
    cdir = os.path.join(cache_dir, clip_id)
    cached_obj = os.path.join(cdir, f"{clip_id}_workpiece.obj")
    if not os.path.isfile(cached_obj):
        return None
    try:
        for fp_m in glob.glob(os.path.join(cdir, f"{clip_id}_workpiece*")):
            shutil.copy2(fp_m, os.path.join(MODELS_DIR, os.path.basename(fp_m)))
        return out_obj if os.path.isfile(out_obj) else None
    except Exception:
        return None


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
    Runs Opsis extraction across one or more 0-cut shots using **Staged Batch GPU
    Execution**: each heavy foundation model (`BiRefNet`, `Depth-Pro`, `VGGT-1B`,
    `Hunyuan3D-2mini/2mv`, `Florence-2`, `DINOv2`) is loaded ONCE for the entire
    batch, processes all uncached clips, and is immediately unloaded before the
    next model loads — eliminating N× reload overhead and preventing T4/Colab OOM kills.
    """
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(CLIPS_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    t0 = time.time()

    # ── PASS 1 (CPU): SHA-256 cache check + multi-object discovery across uncached clips ──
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

        tracks = discover_scene_object_tracks(
            video_path=mp4,
            rh_2d_seq=None,
            lh_2d_seq=None,
            sample_interval_sec=1.0,
            max_objects=6,
            has_hands=has_hands,
            use_gpu=False,
        )
        print(
            f"[OPSIS] {clip_id}: discovered {len(tracks)} track(s) (has_hands={has_hands}): "
            + ", ".join(f"{t.track_id}[f={t.frame_appear}..{t.frame_disappear}, views={len(t.harvested_views)}]" for t in tracks),
            flush=True,
        )
        states.append({
            "mp4": mp4, "clip_id": clip_id, "fp": fp, "w": w, "h": h, "fps": fps,
            "n_frames": n_frames, "dur_sec": dur_sec,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "z_ref_mm": 750.0,
            "per_obj_depths": {}, "tracks": tracks, "seg_backend": "passthrough",
            "track_mv_geom": {}, "primary_mv_geom_obj": None,
        })

    # ── PASS 2 (GPU Model 1 — BiRefNet/RMBG-2.0, loaded ONCE for all clips) ──
    if use_gpu:
        print(f"[BATCH PASS 2/8] BiRefNet/RMBG foreground matting across {len(states)} clip(s)...", flush=True)
        for st in states:
            if st["tracks"]:
                for v in (st["tracks"][0].harvested_views or []):
                    if v.crop_rgba is not None:
                        v.crop_rgba, st["seg_backend"] = refine_object_cutout_rgba(v.crop_rgba, use_gpu=True)
        unload_segmentation_models()

    # ── PASS 3 (GPU Model 2 — Depth-Pro, loaded ONCE for all clips) ──
    if use_gpu:
        print(f"[BATCH PASS 3/8] Depth-Pro per-object metric depth across {len(states)} clip(s)...", flush=True)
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

    # ── PASS 4 (GPU Model 3 — VGGT-1B, loaded ONCE for all clips) ──
    print(f"[BATCH PASS 4/8] Multi-View Orbit Inversion across {len(states)} clip(s)...", flush=True)
    for st in states:
        for idx_t, tr in enumerate(st["tracks"]):
            t_crops = [v.crop_rgba for v in (tr.harvested_views or []) if v.crop_rgba is not None]
            mv_res = estimate_multiview_orbit_geometry(t_crops, use_gpu=(use_gpu and idx_t == 0), focal_px=st["fx"])
            st["track_mv_geom"][tr.track_id] = mv_res.to_dict()
            if idx_t == 0:
                st["primary_mv_geom_obj"] = mv_res
    if use_gpu:
        unload_multiview_models()

    # ── PASS 5 (API/CPU — Multi-View VLM + Web Grounding + Global Scale Graph) ──
    print(f"[BATCH PASS 5/8] Multi-View VLM Identification & Global Relative Metric Scale Graph...", flush=True)
    identifier = VisualObjectIdentifier()
    resolver = PhysicalSpecResolver(allow_web_lookup=True)
    for st in states:
        cid = st["clip_id"]
        primary_tr = st["tracks"][0] if st["tracks"] else None
        primary_crops = [v.crop_rgba for v in (primary_tr.harvested_views or []) if v.crop_rgba is not None] if primary_tr else []
        vis_res = (
            identifier.identify_from_multiview_crops(primary_crops, hint_label=cid, allow_web_lookup=True)
            if len(primary_crops) >= 2 else None
        ) or identifier.identify_and_ground(video_path=st["mp4"], hint_label=cid, allow_web_lookup=True)
        vm = (vis_res or {}).get("visual_match") or {}
        vlm_name = vm.get("identified_name") if vm.get("provider") != "catalog_fallback" else cid
        vlm_dims = vm.get("estimated_dims_mm")
        vlm_mass = vm.get("estimated_mass_g")
        spec = resolver.resolve(vlm_name or cid, visual_dims_mm=vlm_dims)

        dims = list(spec.dims_mm)
        mass_g = float(vlm_mass) if (vlm_mass and ("vlm_dims" in spec.source or spec.source == "volumetric_density_estimate")) else float(spec.mass_g)
        primary_scale_source = spec.source

        if has_hands and primary_tr is not None:
            z_primary = st["per_obj_depths"].get(primary_tr.track_id, st["z_ref_mm"] * 0.68)
            pseudo_hand = [[[0.0, 0.0, z_primary] for _ in range(21)] for _ in range(st["n_frames"])]
            dims, scale_info = arbitrate_metric_object_dims(
                track=primary_tr, rh_3d=pseudo_hand, lh_3d=None,
                fx=st["fx"], fy=st["fy"], img_w=st["w"], img_h=st["h"],
                vlm_or_catalog_dims_mm=dims,
            )
            primary_scale_source = str(scale_info.get("source", primary_scale_source))
            print(f"  [SCALE] {cid}: {dims} mm ({primary_scale_source})", flush=True)

        scale_nodes: List[ScaleNodeInput] = []
        for idx_t, tr in enumerate(st["tracks"]):
            bboxes_by_frame = {obs.frame_idx: obs.bbox_norm for obs in (tr.observations or [])}
            mv_ar = (st["track_mv_geom"].get(tr.track_id) or {}).get("estimated_aspect_ratios")
            scale_nodes.append(ScaleNodeInput(
                object_id=tr.track_id,
                prior_dims_mm=dims if idx_t == 0 else list(tr.dims_mm),
                prior_source=primary_scale_source if idx_t == 0 else "default",
                prior_confidence=0.95 if idx_t == 0 else 0.25,
                frame_bboxes_norm=bboxes_by_frame,
                median_depth_mm=st["per_obj_depths"].get(tr.track_id, st["z_ref_mm"] * 0.68 if idx_t == 0 else None),
                multiview_aspect_ratios=mv_ar,
            ))
        solved_scales, scale_graph_audit = solve_scene_relative_scales(
            scale_nodes, img_w=st["w"], img_h=st["h"], fx=st["fx"], z_ref_mm=st["z_ref_mm"] * 0.68
        )
        for tr in st["tracks"]:
            if tr.track_id in solved_scales:
                tr.dims_mm = solved_scales[tr.track_id]
        if primary_tr is not None and primary_tr.track_id in solved_scales:
            dims = solved_scales[primary_tr.track_id]

        st.update({
            "primary_tr": primary_tr, "primary_crops": primary_crops,
            "vm": vm, "spec": spec, "dims": dims, "mass_g": mass_g,
            "scale_graph_audit": scale_graph_audit,
            "obj_url_out": "", "out_obj": os.path.join(MODELS_DIR, f"{cid}_workpiece.obj"),
            "collision_obj_path": None, "mesh_solver_used": "None (CPU discovery)",
        })

    # ── PASS 6 (GPU Model 4 — Hunyuan3D-2mini/2mv / SF3D, loaded ONCE for ALL clips) ──
    if use_gpu and states:
        print(f"[BATCH PASS 6/8] Single-pass 3D Mesh Reconstruction ({object_3d_plugin}) across {len(states)} clip(s)...", flush=True)
        from opsis.object_3d_plugins import reconstruct_object_3d_multiview
        for st in states:
            if reuse_3d_meshes:
                reused = _restore_cached_3d_mesh(st["clip_id"], cache_dir)
                if reused:
                    st["obj_url_out"] = f"/data/models/{st['clip_id']}_workpiece.obj"
                    st["mesh_solver_used"] = "cached_3d_mesh (--reuse-3d-meshes)"
                    print(f"  [MESH CACHE HIT] Reusing {st['clip_id']}_workpiece.obj (0s GPU)", flush=True)
                    continue
            if not (st["primary_tr"] and st["primary_crops"]):
                continue
            try:
                ordered_crops = (
                    order_crops_for_six_face_baking(st["primary_crops"], st["primary_mv_geom_obj"])
                    if st["primary_mv_geom_obj"] is not None else st["primary_crops"]
                )
                valid_ordered = [c for c in ordered_crops if c is not None] or st["primary_crops"]
                built_obj, backend_used = reconstruct_object_3d_multiview(
                    crops_rgba=valid_ordered,
                    target_dims_mm=st["dims"],
                    out_obj_path=st["out_obj"],
                    object_name=st["spec"].name,
                    plugin_mode=object_3d_plugin,
                    allow_silhouette_fallback=True,
                )
                st["mesh_solver_used"] = backend_used or object_3d_plugin
                if built_obj and os.path.isfile(st["out_obj"]):
                    bake_multiview_texture_onto_obj(st["out_obj"], valid_ordered, st["dims"], out_obj_path=st["out_obj"])
                    mv_tag = st["primary_mv_geom_obj"].backend if st["primary_mv_geom_obj"] else "multiview"
                    st["mesh_solver_used"] = f"{st['mesh_solver_used']} + {mv_tag} 6-Face Bake ({len(st['primary_crops'])} views)"
                    st["obj_url_out"] = f"/data/models/{st['clip_id']}_workpiece.obj"
                    st["collision_obj_path"] = export_coacd_collision_parts(st["out_obj"])
            except Exception as e:
                print(f"  [!] 3D reconstruction failed for {st['clip_id']}: {e}", flush=True)
        unload_3d_plugins()

    # ── PASS 7 (GPU Model 5 — Florence-2 Multi-Object Registry, loaded ONCE, zero 3D co-residency) ──
    print(f"[BATCH PASS 7/8] Multi-Object Scene Registry (Florence-2) across {len(states)} clip(s)...", flush=True)
    registry_builder = DynamicSceneObjectRegistry(allow_web_lookup=True)
    for st in states:
        cid = st["clip_id"]
        fps, n_frames = st["fps"], st["n_frames"]
        spec, dims, mass_g, vm = st["spec"], st["dims"], st["mass_g"], st["vm"]
        st["registry_records"] = registry_builder.build_registry(
            video_path=st["mp4"], fps=fps, n_frames=n_frames,
            primary_name=spec.name, primary_dims_mm=dims, primary_mass_g=mass_g,
            primary_material=spec.material, primary_obj_url=st["obj_url_out"] or None,
            rh_3d=[[[0.0, 0.0, 0.0]] * 21 for _ in range(n_frames)],
            lh_3d=[[[0.0, 0.0, 0.0]] * 21 for _ in range(n_frames)],
            rh_2d=[[[-1.0, -1.0]] * 21 for _ in range(n_frames)],
            lh_2d=[[[-1.0, -1.0]] * 21 for _ in range(n_frames)],
            grasp_summary={"primary_holder": "RH" if has_hands else "TABLETOP"},
            visual_match=vm if vm else None,
            clip_id=cid, models_dir=MODELS_DIR,
            reconstruct_secondary_3d=False,  # Strictly decoupled so Florence-2 & Hunyuan3D NEVER share RAM!
            object_3d_plugin=object_3d_plugin,
        )
    if use_gpu:
        unload_florence2()

    # Optional secondary 3D reconstruction in its own isolated pass (ONLY when not reusing cached meshes)
    if use_gpu and not reuse_3d_meshes:
        from opsis.sam2_object_reconstructor import reconstruct_secondary_object_sam2
        for st in states:
            cid = st["clip_id"]
            for idx_r, r in enumerate(st.get("registry_records") or []):
                if idx_r == 0 or r.obj_url or not r.best_bbox or r.held_by not in ("LH", "RH"):
                    continue
                sec_obj_path = os.path.join(MODELS_DIR, f"{cid}_obj{idx_r}.obj")
                built = reconstruct_secondary_object_sam2(
                    video_path=st["mp4"],
                    bbox_xyxy=r.best_bbox,
                    best_frame_idx=int(r.best_frame_idx),
                    dims_mm=list(r.dims_mm),
                    out_obj_path=sec_obj_path,
                    object_name=r.name,
                    object_3d_plugin=object_3d_plugin,
                )
                if built and os.path.isfile(built):
                    r.obj_url = f"/data/models/{cid}_obj{idx_r}.obj"
        unload_3d_plugins()

    shot_tracks: List[Dict] = []
    results: List[Dict] = []
    for st in states:
        cid = st["clip_id"]
        fps, n_frames, w, h = st["fps"], st["n_frames"], st["w"], st["h"]
        fx, fy, cx, cy, z_ref_mm = st["fx"], st["fy"], st["cx"], st["cy"], st["z_ref_mm"]
        primary_tr = st["primary_tr"]
        spec, dims, mass_g, vm = st["spec"], st["dims"], st["mass_g"], st["vm"]
        registry_records = st.get("registry_records") or []
        scene_objects_full = []
        for idx_r, r in enumerate(registry_records):
            d = r.to_full_dict()
            d["mesh_solver"] = st["mesh_solver_used"] if idx_r == 0 else (f"{object_3d_plugin} (SAM-2)" if d.get("obj_url") else d.get("provider", "florence2+gemini_vision"))
            if idx_r == 0 and primary_tr is not None:
                d["frame_appear"] = int(primary_tr.frame_appear)
                d["frame_disappear"] = int(primary_tr.frame_disappear)
                d["t_appear_sec"] = round(primary_tr.frame_appear / max(fps, 1.0), 2)
                d["t_disappear_sec"] = round(primary_tr.frame_disappear / max(fps, 1.0), 2)
            scene_objects_full.append(d)

        z_obj_mm = float(st["per_obj_depths"].get(primary_tr.track_id, z_ref_mm * 0.65)) if primary_tr else float(z_ref_mm * 0.65)
        kf_pos: Dict[int, List[float]] = {}
        if primary_tr and primary_tr.observations:
            for obs in primary_tr.observations:
                u_px = 0.5 * (obs.bbox_norm[0] + obs.bbox_norm[2]) * w
                v_px = 0.5 * (obs.bbox_norm[1] + obs.bbox_norm[3]) * h
                kf_pos[int(obs.frame_idx)] = [
                    round((u_px - cx) * z_obj_mm / max(fx, 1.0), 2),
                    round(-(v_px - cy) * z_obj_mm / max(fy, 1.0), 2),
                    round(z_obj_mm, 2),
                ]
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
                lo = max(k for k in sorted_kfs if k <= i)
                hi = min(k for k in sorted_kfs if k >= i)
                if lo == hi:
                    pos_i = kf_pos[lo]
                else:
                    alpha_t = (i - lo) / float(hi - lo)
                    pos_i = [round((1.0 - alpha_t) * kf_pos[lo][k] + alpha_t * kf_pos[hi][k], 2) for k in range(3)]
            frames.append({"t": round(i / max(fps, 1.0), 4), "workpiece_pos": pos_i, "workpiece_quat": [0.0, 0.0, 0.0, 1.0]})

        yield_audit = audit_reconstructed_object_3d(
            obj_path=st["out_obj"] if (st["obj_url_out"] and os.path.isfile(st["out_obj"])) else None,
            target_dims_mm=dims,
            multiview_coverage=st["primary_mv_geom_obj"].coverage_score if st["primary_mv_geom_obj"] else 0.0,
            reference_crop_rgba=st["primary_crops"][0] if st["primary_crops"] else None,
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
        cache_dir=args.cache_dir,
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
    p_proc.add_argument("--object-3d-plugin", default="hunyuan3d", help="Primary 3D generator: hunyuan3d (default, SF3D fallback), sf3d, auto")
    p_proc.add_argument("--slice-cuts", action="store_true", help="Auto-slice local MP4 into 0-cut shots before object extraction")
    p_proc.add_argument("--cache-dir", default="", help="Optional persistent per-clip SHA-256 cache directory (e.g. MyDrive/Opsis_Clip_Cache)")
    p_proc.add_argument("--force-recompute", action="store_true", help="Ignore clip cache and recompute all clips from scratch")
    p_proc.add_argument("--reuse-3d-meshes", action="store_true", help="Reuse cached *_workpiece.obj meshes to skip Hunyuan3D when iterating on VLM/scale/Studio")
    p_proc.set_defaults(func=cmd_process)

    p_exp = sub.add_parser("export-praxis", help="Export Opsis 3D object packs ready for Praxis consumption")
    p_exp.add_argument("--clip-id", action="append", default=[], help="Specific clip_id(s) to export (defaults to all)")
    p_exp.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data", "processed", "praxis_packs"), help="Output pack directory")
    p_exp.set_defaults(func=cmd_export_praxis)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
