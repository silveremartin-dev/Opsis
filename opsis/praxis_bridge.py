"""
Opsis -> Praxis Zero-Friction Object Pack Bridge (`opsis/praxis_bridge.py`).

Implements the "Opsis produces, Praxis consumes" contract (Opsis Roadmap Phase 7):
- Opsis extracts metric, multi-view textured 3D objects (`.obj`, `.mtl`, `.png`),
  CoACD convex collision hulls (`*_collision.obj`), camera optics, physical specs,
  and multi-object lifecycles (`scene_objects`).
- Praxis consumes these pre-computed object packs directly — skipping redundant
  3D object reconstruction while still running bimanual hand tracking (WiLoR /
  TemporalHandLifterNet), grasp-coupled 6-DoF, SDF contact sanitization, MuJoCo 3.x
  replay, and LeRobot Parquet export.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import zipfile
from typing import Dict, List, Optional


def _parse_dims_list(dims_raw) -> List[float]:
    if isinstance(dims_raw, dict):
        return [
            float(dims_raw.get("width", 50.0)),
            float(dims_raw.get("depth", 40.0)),
            float(dims_raw.get("height", 60.0)),
        ]
    if isinstance(dims_raw, (list, tuple)) and len(dims_raw) >= 3:
        return [float(dims_raw[0]), float(dims_raw[1]), float(dims_raw[2])]
    return [50.0, 40.0, 60.0]


def _build_pack_dict(
    clip_id: str,
    traj: Dict,
    dst_models_dir: str,
    source_label: str,
) -> Dict:
    dims = _parse_dims_list(traj.get("workpiece_dims_mm"))
    pspec = traj.get("physical_spec") or {}
    wphys = traj.get("workpiece_physics") or {}
    mass_g = float(pspec.get("mass_g") or wphys.get("estimated_mass_g") or 195.0)

    primary_obj = os.path.join(dst_models_dir, f"{clip_id}_workpiece.obj")
    obj_url = f"/data/models/{clip_id}_workpiece.obj" if os.path.isfile(primary_obj) else (traj.get("obj_url") or "")

    collision_candidate = os.path.join(dst_models_dir, f"{clip_id}_workpiece_collision.obj")
    collision_obj_path = collision_candidate if os.path.isfile(collision_candidate) else None

    secondary_objs = sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(dst_models_dir, f"{clip_id}_obj*.obj"))
    )

    return {
        "clip_id": clip_id,
        "workpiece_name": str(traj.get("workpiece_name") or pspec.get("name") or "Manipulated Object"),
        "workpiece_dims_mm": dims,
        "workpiece_mass_g": mass_g,
        "physical_spec": pspec,
        "visual_object_id": traj.get("visual_object_id"),
        "scene_objects": list(traj.get("scene_objects") or []),
        "obj_url": obj_url,
        "primary_obj_path": primary_obj if os.path.isfile(primary_obj) else None,
        "collision_obj_path": collision_obj_path,
        "secondary_obj_files": secondary_objs,
        "camera_intrinsics": traj.get("camera_intrinsics") or {},
        "sota_bricks_used": traj.get("sota_bricks_used") or {},
        "yield_audit": traj.get("yield_audit") or {},
        "source": source_label,
    }


def export_praxis_object_pack(
    clip_id: str,
    opsis_root: str,
    out_dir: str,
) -> Optional[str]:
    """
    Exports a self-contained per-clip Opsis object pack into `<out_dir>/<clip_id>/`
    ready for zero-friction consumption by Praxis.
    Returns the created pack directory path, or None if the clip trajectory is missing.
    """
    traj_src = os.path.join(opsis_root, "data", "processed", f"{clip_id}_trajectory.json")
    if not os.path.isfile(traj_src):
        return None

    pack_dir = os.path.join(out_dir, clip_id)
    models_out = os.path.join(pack_dir, "models")
    os.makedirs(models_out, exist_ok=True)

    shutil.copy2(traj_src, os.path.join(pack_dir, f"{clip_id}_trajectory.json"))

    models_src = os.path.join(opsis_root, "data", "models")
    copied_files: List[str] = []
    if os.path.isdir(models_src):
        patterns = [
            os.path.join(models_src, f"{clip_id}_workpiece*"),
            os.path.join(models_src, f"{clip_id}_obj*"),
        ]
        for pat in patterns:
            for src in sorted(glob.glob(pat)):
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(models_out, os.path.basename(src)))
                    copied_files.append(os.path.basename(src))

    manifest = {
        "schema": "opsis_praxis_object_pack_v1",
        "clip_id": clip_id,
        "trajectory_file": f"{clip_id}_trajectory.json",
        "model_files": copied_files,
    }
    with open(os.path.join(pack_dir, "pack_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    return pack_dir


def load_opsis_object_pack(
    clip_id: str,
    opsis_source: str,
    dst_models_dir: str,
) -> Optional[Dict]:
    """
    Loads pre-computed Opsis 3D objects & metadata for `clip_id` into `dst_models_dir`.

    Supports four transparent source layouts:
    1. A direct per-clip pack directory: `<opsis_source>/<clip_id>/<clip_id>_trajectory.json`
    2. An Opsis repository / Drive output tree: `<opsis_source>/data/processed/<clip_id>_trajectory.json`
    3. A flat output directory containing `<clip_id>_trajectory.json` and `<clip_id>_workpiece*`
    4. A `.zip` bundle (`opsis_studio_bundle.zip` directly or inside `<opsis_source>/`)

    Returns a structured object pack dict on hit, or None on miss.
    """
    if not opsis_source or not os.path.exists(opsis_source):
        return None

    os.makedirs(dst_models_dir, exist_ok=True)

    # Case 4a: opsis_source itself is a .zip bundle
    zip_candidates: List[str] = []
    if os.path.isfile(opsis_source) and opsis_source.lower().endswith(".zip"):
        zip_candidates.append(opsis_source)
    elif os.path.isdir(opsis_source):
        # Case 1: per-clip pack directory
        pack_dir = os.path.join(opsis_source, clip_id)
        pack_traj = os.path.join(pack_dir, f"{clip_id}_trajectory.json")
        if os.path.isfile(pack_traj):
            with open(pack_traj, "r", encoding="utf-8") as f:
                traj = json.load(f)
            models_sub = os.path.join(pack_dir, "models")
            src_m = models_sub if os.path.isdir(models_sub) else pack_dir
            for pat in (f"{clip_id}_workpiece*", f"{clip_id}_obj*"):
                for p in glob.glob(os.path.join(src_m, pat)):
                    if os.path.isfile(p):
                        shutil.copy2(p, os.path.join(dst_models_dir, os.path.basename(p)))
            return _build_pack_dict(clip_id, traj, dst_models_dir, source_label=f"opsis_pack:{pack_dir}")

        # Case 2: Opsis repo / Drive data tree
        tree_traj = os.path.join(opsis_source, "data", "processed", f"{clip_id}_trajectory.json")
        if os.path.isfile(tree_traj):
            with open(tree_traj, "r", encoding="utf-8") as f:
                traj = json.load(f)
            src_m = os.path.join(opsis_source, "data", "models")
            if os.path.isdir(src_m):
                for pat in (f"{clip_id}_workpiece*", f"{clip_id}_obj*"):
                    for p in glob.glob(os.path.join(src_m, pat)):
                        if os.path.isfile(p):
                            shutil.copy2(p, os.path.join(dst_models_dir, os.path.basename(p)))
            return _build_pack_dict(clip_id, traj, dst_models_dir, source_label=f"opsis_tree:{opsis_source}")

        # Case 3: flat directory
        flat_traj = os.path.join(opsis_source, f"{clip_id}_trajectory.json")
        if os.path.isfile(flat_traj):
            with open(flat_traj, "r", encoding="utf-8") as f:
                traj = json.load(f)
            for pat in (f"{clip_id}_workpiece*", f"{clip_id}_obj*"):
                for p in glob.glob(os.path.join(opsis_source, pat)):
                    if os.path.isfile(p):
                        shutil.copy2(p, os.path.join(dst_models_dir, os.path.basename(p)))
            return _build_pack_dict(clip_id, traj, dst_models_dir, source_label=f"opsis_flat:{opsis_source}")

        # Case 4b: opsis_studio_bundle.zip inside opsis_source
        default_zip = os.path.join(opsis_source, "opsis_studio_bundle.zip")
        if os.path.isfile(default_zip):
            zip_candidates.append(default_zip)

    # Extract matching clip assets from zip bundle
    traj_member = f"data/processed/{clip_id}_trajectory.json"
    for zpath in zip_candidates:
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                if traj_member not in names:
                    continue
                traj = json.loads(zf.read(traj_member).decode("utf-8"))
                prefix_wp = f"data/models/{clip_id}_workpiece"
                prefix_obj = f"data/models/{clip_id}_obj"
                for nm in names:
                    if nm.startswith(prefix_wp) or nm.startswith(prefix_obj):
                        base = os.path.basename(nm)
                        if base:
                            with open(os.path.join(dst_models_dir, base), "wb") as out_f:
                                out_f.write(zf.read(nm))
                return _build_pack_dict(clip_id, traj, dst_models_dir, source_label=f"opsis_zip:{zpath}")
        except Exception:
            continue

    return None
