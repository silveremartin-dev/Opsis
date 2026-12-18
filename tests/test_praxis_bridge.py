"""Unit tests for Opsis -> Praxis zero-friction object pack bridge."""

import json
import os

import trimesh

from opsis.praxis_bridge import export_praxis_object_pack, load_opsis_object_pack


def test_export_and_load_praxis_object_pack(tmp_path):
    opsis_root = tmp_path / "opsis"
    (opsis_root / "data" / "processed").mkdir(parents=True)
    (opsis_root / "data" / "models").mkdir(parents=True)

    cid = "yt_bridge_unit_test"
    traj = {
        "clip_id": cid,
        "workpiece_name": "Spray Can",
        "workpiece_dims_mm": {"width": 65.0, "depth": 65.0, "height": 180.0},
        "physical_spec": {"name": "Spray Can", "mass_g": 240.0, "dims_mm": [65.0, 65.0, 180.0]},
        "scene_objects": [{"object_id": "obj_0", "name": "Spray Can"}],
    }
    (opsis_root / "data" / "processed" / f"{cid}_trajectory.json").write_text(json.dumps(traj), encoding="utf-8")
    trimesh.creation.cylinder(radius=32.5, height=180.0).export(
        str(opsis_root / "data" / "models" / f"{cid}_workpiece.obj")
    )

    out_packs = tmp_path / "packs"
    pack_dir = export_praxis_object_pack(cid, str(opsis_root), str(out_packs))
    assert pack_dir is not None and os.path.isfile(os.path.join(pack_dir, "pack_manifest.json"))

    dst_models = tmp_path / "praxis_models"
    loaded = load_opsis_object_pack(cid, str(out_packs), str(dst_models))
    assert loaded is not None
    assert loaded["workpiece_name"] == "Spray Can"
    assert loaded["workpiece_mass_g"] == 240.0
    assert os.path.isfile(dst_models / f"{cid}_workpiece.obj")
