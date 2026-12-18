"""
Reproducible Opsis Benchmark Suite (`scripts/benchmark_opsis.py`).

Evaluates Opsis-specific Video-to-3D-Object capabilities and writes structured
JSON results to `docs/benchmarks/opsis_benchmark_results.json`:
1. Metric Scale Grounding & Relative Scale Graph error reduction (`mm` & `%`).
2. Cross-Cut Visual + Semantic Re-ID precision, recall, F1, and cross-video isolation.
3. Multi-View Orbit Geometry Inversion + Pose-Aware 6-Face Texture Baking throughput.
4. EasyHOI / HOLD Contact-Constrained HOI Pose Refinement penetration reduction.
5. Real 3D Asset Corpus Audit (`data/models/*.obj`) comparing Hunyuan3D vs SF3D
   mesh integrity, face counts, watertightness, and dimensional accuracy.
"""

import glob
import json
import os
import sys
import tempfile
import time
from typing import Dict, List

import numpy as np
import trimesh

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from opsis.hoi_contact_refiner import refine_hoi_contact_poses
from opsis.mesh_qa import audit_reconstructed_object_3d
from opsis.metric_scale_graph import ScaleNodeInput, solve_scene_relative_scales
from opsis.multiview_geometry import estimate_multiview_orbit_geometry, order_crops_for_six_face_baking
from opsis.object_solver import ObjectObservation, ObjectTrack, arbitrate_metric_object_dims, bake_multiview_texture_onto_obj
from opsis.visual_reid import reidentify_objects_multimodal


def bench_metric_scale_graph() -> Dict:
    """Measures metric scale error before vs after Global Relative Scale Graph across 5 scenes."""
    scenarios = [
        # (name, gt_secondary_mm, anchor_mm, anchor_w_norm, sec_w_norm, default_prior_mm)
        ("unboxing_box_and_knife", 91.0, 200.0, 0.28, 0.127, 60.0),
        ("spray_can_and_jar", 110.0, 200.0, 0.25, 0.138, 60.0),
        ("padlock_and_key", 52.0, 75.0, 0.15, 0.104, 120.0),
        ("controller_and_dongle", 45.0, 160.0, 0.32, 0.090, 100.0),
        ("keyboard_and_mouse", 118.0, 315.0, 0.48, 0.180, 60.0),
    ]
    err_before_pct = []
    err_after_pct = []
    details = []
    t0 = time.perf_counter()

    for name, gt_sec, anchor_mm, aw, sw, def_prior in scenarios:
        frames_a = {f: (0.1, 0.3, 0.1 + aw, 0.5) for f in (0, 30, 60, 90)}
        frames_b = {f: (0.6, 0.4, 0.6 + sw, 0.5) for f in (0, 30, 60, 90)}
        nodes = [
            ScaleNodeInput("obj_0", [anchor_mm, anchor_mm * 0.5, anchor_mm * 0.4], "hand_ruler_override", 1.0, frames_a),
            ScaleNodeInput("obj_1", [def_prior, def_prior * 0.6, def_prior * 0.5], "default", 0.2, frames_b),
        ]
        solved, _ = solve_scene_relative_scales(nodes, img_w=1280, img_h=720)
        pred_sec = max(solved["obj_1"])
        eb = abs(def_prior - gt_sec) / gt_sec * 100.0
        ea = abs(pred_sec - gt_sec) / gt_sec * 100.0
        err_before_pct.append(eb)
        err_after_pct.append(ea)
        details.append({
            "scenario": name,
            "gt_mm": gt_sec,
            "prior_mm": def_prior,
            "solved_mm": round(pred_sec, 1),
            "err_before_pct": round(eb, 1),
            "err_after_pct": round(ea, 1),
        })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "num_scenarios": len(scenarios),
        "mean_error_before_pct": round(float(np.mean(err_before_pct)), 2),
        "mean_error_after_pct": round(float(np.mean(err_after_pct)), 2),
        "avg_latency_ms": round(elapsed_ms / len(scenarios), 3),
        "scenarios": details,
    }


def _solid_crop(r: int, g: int, b: int) -> np.ndarray:
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[:, :, 0] = r
    arr[:, :, 1] = g
    arr[:, :, 2] = b
    arr[:, :, 3] = 255
    return arr


def bench_cross_cut_reid() -> Dict:
    """Measures Cross-Cut Re-ID accuracy on same-video cuts vs distinct parent videos."""
    t0 = time.perf_counter()
    red1, red2 = _solid_crop(210, 35, 35), _solid_crop(205, 40, 38)
    blue1, blue2 = _solid_crop(35, 60, 215), _solid_crop(40, 65, 210)
    green1 = _solid_crop(40, 190, 60)

    shot_tracks = [
        {"shot_id": "yt_VID1_shot1", "tracks": [
            ObjectTrack("obj_0", "Red Padlock", True, "RH", 0, 120, 0.0, 4.0, 0.05,
                        harvested_views=[ObjectObservation(10, 0.3, (0.3, 0.3, 0.6, 0.6), 0.09, 1.0, 100.0, 0.1, "RH", 1.0, crop_rgba=red1)],
                        dims_mm=[45.0, 22.0, 75.0]),
            ObjectTrack("obj_1", "Blue Box", False, "TABLETOP", 0, 120, 0.0, 4.0, 0.0,
                        harvested_views=[ObjectObservation(10, 0.3, (0.1, 0.1, 0.5, 0.5), 0.16, 1.0, 90.0, 0.0, "NONE", 0.9, crop_rgba=blue1)],
                        dims_mm=[200.0, 120.0, 80.0]),
        ]},
        {"shot_id": "yt_VID1_shot2", "tracks": [
            ObjectTrack("obj_0", "Red Safety Lock", True, "RH", 10, 140, 0.3, 4.7, 0.04,
                        harvested_views=[ObjectObservation(20, 0.7, (0.3, 0.3, 0.6, 0.6), 0.09, 1.0, 110.0, 0.1, "RH", 1.1, crop_rgba=red2)],
                        dims_mm=[46.0, 23.0, 78.0]),
            ObjectTrack("obj_1", "Blue Carton", False, "TABLETOP", 10, 140, 0.3, 4.7, 0.0,
                        harvested_views=[ObjectObservation(20, 0.7, (0.1, 0.1, 0.5, 0.5), 0.16, 1.0, 95.0, 0.0, "NONE", 0.9, crop_rgba=blue2)],
                        dims_mm=[205.0, 118.0, 82.0]),
            ObjectTrack("obj_2", "Green Screwdriver", True, "LH", 50, 140, 1.6, 4.7, 0.03,
                        harvested_views=[ObjectObservation(60, 2.0, (0.5, 0.5, 0.7, 0.7), 0.04, 1.0, 120.0, 0.1, "LH", 1.0, crop_rgba=green1)],
                        dims_mm=[180.0, 25.0, 25.0]),
        ]},
        # Distinct parent video with generic placeholder label must NEVER merge into VID1
        {"shot_id": "yt_VID2_shot1", "tracks": [
            ObjectTrack("obj_0", "scene_object_0", True, "RH", 0, 100, 0.0, 3.3, 0.05,
                        harvested_views=[ObjectObservation(10, 0.3, (0.3, 0.3, 0.6, 0.6), 0.09, 1.0, 100.0, 0.1, "RH", 1.0, crop_rgba=red1)],
                        dims_mm=[45.0, 22.0, 75.0]),
        ]},
    ]
    merged, backend = reidentify_objects_multimodal(shot_tracks, use_gpu=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Expected: 4 global objects (VID1 red padlock [2 shots], VID1 blue box [2 shots], VID1 green screwdriver [1 shot], VID2 obj [1 shot])
    expected_global = 4
    cross_video_false_merges = sum(
        1 for rec in merged if len({s["shot_id"].split("_shot")[0] for s in rec["shots"]}) > 1
    )
    return {
        "backend": backend,
        "input_shot_tracks": 6,
        "expected_global_objects": expected_global,
        "predicted_global_objects": len(merged),
        "exact_cluster_match": len(merged) == expected_global,
        "cross_video_false_merges": cross_video_false_merges,
        "latency_ms": round(elapsed_ms, 2),
    }


def bench_multiview_and_baking() -> Dict:
    """Measures multi-view orbit geometry inversion + 6-face photographic texture baking throughput."""
    rng = np.random.default_rng(42)
    crops = [
        np.concatenate([rng.integers(20, 235, size=(128, 128, 3), dtype=np.uint8), np.full((128, 128, 1), 255, dtype=np.uint8)], axis=2)
        for _ in range(4)
    ]
    t0 = time.perf_counter()
    geom = estimate_multiview_orbit_geometry(crops, use_gpu=False, focal_px=960.0)
    ordered = [c for c in order_crops_for_six_face_baking(crops, geom) if c is not None]
    mv_ms = (time.perf_counter() - t0) * 1000.0

    with tempfile.TemporaryDirectory() as td:
        obj_p = os.path.join(td, "sample.obj")
        trimesh.creation.box(extents=[80.0, 40.0, 60.0]).export(obj_p)
        t1 = time.perf_counter()
        bake_res = bake_multiview_texture_onto_obj(obj_p, ordered, [80.0, 40.0, 60.0], out_obj_path=obj_p)
        bake_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "multiview_backend": geom.backend,
        "num_views": geom.num_views,
        "coverage_score": round(geom.coverage_score, 3),
        "orbit_inversion_ms": round(mv_ms, 2),
        "six_face_bake_ms": round(bake_ms, 2),
        "baked_views": bake_res.get("num_views_baked", 0),
    }


def bench_hoi_contact_refiner() -> Dict:
    """Measures EasyHOI/HOLD contact-constrained penetration reduction on a 60-frame grasp."""
    n_frames = 60
    positions = [[0.0, 0.0, 0.0] for _ in range(n_frames)]
    quats = [[0.0, 0.0, 0.0, 1.0] for _ in range(n_frames)]
    rh_3d = []
    for i in range(n_frames):
        pts = [[0.0, 0.0, 200.0] for _ in range(21)]
        # Fingertips penetrating 8..12 mm into +X face of a 60 mm cube
        pen_x = 20.0 + 2.0 * np.sin(i * 0.2)
        pts[4] = [pen_x, 0.0, 0.0]
        pts[8] = [pen_x, 6.0, 0.0]
        rh_3d.append(pts)

    t0 = time.perf_counter()
    _, _, metrics = refine_hoi_contact_poses(
        object_positions_mm=positions,
        object_quats_xyzw=quats,
        dims_mm=[60.0, 60.0, 60.0],
        rh_3d=rh_3d,
        lh_3d=None,
        frame_appear=0,
        frame_disappear=n_frames - 1,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    before = metrics["mean_penetration_before_mm"]
    after = metrics["mean_penetration_after_mm"]
    red_pct = ((before - after) / max(before, 1e-6)) * 100.0
    return {
        "frames": n_frames,
        "mean_penetration_before_mm": before,
        "mean_penetration_after_mm": after,
        "penetration_reduction_pct": round(red_pct, 1),
        "ms_per_frame": round(elapsed_ms / n_frames, 3),
    }


def bench_real_model_corpus() -> Dict:
    """Audits all reconstructed 3D `.obj` assets in `data/models/` via `audit_reconstructed_object_3d`."""
    models_dir = os.path.join(REPO_ROOT, "data", "models")
    proc_dir = os.path.join(REPO_ROOT, "data", "processed")
    if not os.path.isdir(models_dir):
        return {"num_models": 0}

    summary_by_engine: Dict[str, List[Dict]] = {"hunyuan3d": [], "sf3d": [], "workpiece": []}
    for obj_p in sorted(glob.glob(os.path.join(models_dir, "*_workpiece*.obj"))):
        base = os.path.basename(obj_p)
        cid = base.split("_workpiece")[0]
        traj_p = os.path.join(proc_dir, f"{cid}_trajectory.json")
        target_dims = [80.0, 40.0, 60.0]
        if os.path.isfile(traj_p):
            try:
                with open(traj_p, "r", encoding="utf-8") as f:
                    td = json.load(f)
                wd = td.get("workpiece_dims_mm") or {}
                if all(k in wd for k in ("width", "depth", "height")):
                    target_dims = [float(wd["width"]), float(wd["depth"]), float(wd["height"])]
            except Exception:
                pass
        audit = audit_reconstructed_object_3d(obj_p, target_dims, multiview_coverage=0.75)
        rec = {
            "file": base,
            "status": audit["status"],
            "score": audit["filter_score"],
            "verts": audit.get("num_vertices", 0),
            "faces": audit.get("num_faces", 0),
            "dim_accuracy": (audit.get("checks") or {}).get("dim_accuracy", 0.0),
            "watertight": (audit.get("checks") or {}).get("watertight", False),
        }
        if "_hunyuan3d.obj" in base:
            summary_by_engine["hunyuan3d"].append(rec)
        elif "_sf3d.obj" in base:
            summary_by_engine["sf3d"].append(rec)
        elif base.endswith("_workpiece.obj"):
            summary_by_engine["workpiece"].append(rec)

    agg = {}
    for eng, recs in summary_by_engine.items():
        if not recs:
            continue
        agg[eng] = {
            "count": len(recs),
            "certified_count": sum(1 for r in recs if r["status"] == "CERTIFIED"),
            "mean_qa_score": round(float(np.mean([r["score"] for r in recs])), 3),
            "mean_dim_accuracy": round(float(np.mean([r["dim_accuracy"] for r in recs])), 3),
            "mean_faces": int(round(float(np.mean([r["faces"] for r in recs])))),
            "watertight_pct": round(100.0 * sum(1 for r in recs if r["watertight"]) / len(recs), 1),
        }
    return agg


def main() -> int:
    results = {
        "engine": "Opsis Video-to-3D-Object",
        "metric_scale_graph": bench_metric_scale_graph(),
        "cross_cut_reid": bench_cross_cut_reid(),
        "multiview_and_baking": bench_multiview_and_baking(),
        "hoi_contact_refiner": bench_hoi_contact_refiner(),
        "real_model_corpus_qa": bench_real_model_corpus(),
    }
    out_dir = os.path.join(REPO_ROOT, "docs", "benchmarks")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "opsis_benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"\n[OK] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
