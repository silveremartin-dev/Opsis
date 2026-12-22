"""Unit tests for Phase 8: Cross-Video Canonical 3D Object Library & 3-Branch Intake."""

import os
import zipfile
import io

from opsis.object_library import (
    CanonicalObjectLibrary,
    canonical_object_key,
    infer_semantic_family,
)


def _write_dummy_obj(path: str, tag: str = "v1") -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {tag}\nmtllib test.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    base = os.path.splitext(path)[0]
    with open(base + ".mtl", "w", encoding="utf-8") as f:
        f.write("newmtl mat0\nmap_Kd test.png\n")
    with open(base + ".png", "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + tag.encode("utf-8"))
    return path


def test_canonical_key_and_family():
    assert canonical_object_key("American Lock 1100 Red Padlock") == "american_lock_1100_red_padlock"
    assert infer_semantic_family("American Lock 1100 Padlock") == "padlock_lock"
    assert infer_semantic_family("Victorinox Swiss Army Knife") == "knife_blade"
    assert infer_semantic_family("DualSense packaging box") == "packaging_box"


def test_library_register_lookup_upgrade_and_export(tmp_path):
    lib = CanonicalObjectLibrary(library_dir=str(tmp_path / "lib"))
    obj1 = _write_dummy_obj(str(tmp_path / "knife_v1.obj"), "v1")
    e1 = lib.register_object(
        name="Victorinox Swiss Army Knife Electrical Engineer",
        obj_path=obj1,
        dims_mm=[113.0, 28.0, 18.0],
        mass_g=92.0,
        material="steel_aluminum",
        mesh_solver="Hunyuan3D-2mini",
        qa_score=0.79,
        clip_id="yt_KMZAdG07tCQ_shot1_0s_10s",
    )
    assert e1 is not None
    lib.save()

    # Branch 1: video already indexed
    assert lib.lookup_video("yt_KMZAdG07tCQ_shot1_0s_10s") is not None

    # Branch 2: fuzzy lookup from a second video with compatible dimensions
    hit = lib.lookup_object("Victorinox Swiss Army Knife", dims_mm=[115.0, 30.0, 20.0])
    assert hit is not None
    assert hit["object_key"] == e1["object_key"]

    # Incompatible scale (>1.55x) must NOT falsely match
    assert lib.lookup_object("Victorinox Swiss Army Knife", dims_mm=[400.0, 200.0, 150.0]) is None

    # Branch 3: higher-QA mesh from second clip upgrades canonical asset and appends source video
    obj2 = _write_dummy_obj(str(tmp_path / "knife_v2.obj"), "v2_upgraded")
    e2 = lib.register_object(
        name="Victorinox Swiss Army Knife",
        obj_path=obj2,
        dims_mm=[113.3, 28.0, 18.3],
        mass_g=92.0,
        material="steel_aluminum",
        mesh_solver="Hunyuan3D-2mini",
        qa_score=0.86,
        clip_id="yt_KMZAdG07tCQ_shot3_20s_54s",
    )
    assert e2["object_key"] == e1["object_key"]
    assert e2["qa_score"] == 0.86
    assert len(e2["source_videos"]) == 2
    canonical_obj = lib.get_canonical_mesh_path(e2)
    assert canonical_obj is not None and "v2_upgraded" in open(canonical_obj).read()

    # Praxis ZIP pack export contains .obj, .mtl, .png, and metadata.json
    exported = lib.export_object_zip_bytes(e2["object_key"])
    assert exported is not None
    fname, data = exported
    assert fname.endswith(".zip")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        assert any(n.endswith(".obj") for n in names)
        assert any(n.endswith("metadata.json") for n in names)
