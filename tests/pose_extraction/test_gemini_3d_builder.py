"""Unit tests for the 100% Gemini Procedural 3D CAD Builder (`opsis/gemini_3d_builder.py`)."""

import os
import tempfile

import trimesh

from opsis.gemini_3d_builder import assemble_cad_parts_to_obj


def test_assemble_cad_parts_to_obj_builds_clean_low_poly_multimaterial_mesh():
    parts = [
        {"type": "box", "pos_mm": [0, 0, 0], "size_mm": [120, 40, 22], "rotation_deg": [0, 0, 0], "material": "White_Body", "color_rgb": [0.92, 0.92, 0.94], "shininess": 90},
        {"type": "capsule", "pos_mm": [-55, -35, 0], "size_mm": [30, 30, 75], "rotation_deg": [0, 0, 18], "material": "White_Body", "color_rgb": [0.92, 0.92, 0.94], "shininess": 90},
        {"type": "capsule", "pos_mm": [55, -35, 0], "size_mm": [30, 30, 75], "rotation_deg": [0, 0, -18], "material": "White_Body", "color_rgb": [0.92, 0.92, 0.94], "shininess": 90},
        {"type": "cylinder", "pos_mm": [-22, -8, 14], "size_mm": [18, 18, 12], "rotation_deg": [90, 0, 0], "material": "Black_Stick", "color_rgb": [0.1, 0.1, 0.12], "shininess": 40},
        {"type": "cylinder", "pos_mm": [22, -8, 14], "size_mm": [18, 18, 12], "rotation_deg": [90, 0, 0], "material": "Black_Stick", "color_rgb": [0.1, 0.1, 0.12], "shininess": 40},
    ]
    with tempfile.TemporaryDirectory() as td:
        out_obj = os.path.join(td, "dualsense_test.obj")
        res = assemble_cad_parts_to_obj(parts, target_dims_mm=[160.0, 66.0, 106.0], out_obj_path=out_obj, max_faces=8000)
        assert res == out_obj
        assert os.path.isfile(out_obj)
        mtl_p = os.path.join(td, "dualsense_test.mtl")
        assert os.path.isfile(mtl_p)
        mtl_txt = open(mtl_p, "r", encoding="utf-8").read()
        assert "newmtl White_Body" in mtl_txt
        assert "newmtl Black_Stick" in mtl_txt

        mesh = trimesh.load(out_obj, force="mesh")
        assert 100 <= len(mesh.faces) <= 8000
        ext = sorted(float(x) for x in mesh.extents)
        assert abs(ext[0] - 66.0) < 2.0
        assert abs(ext[1] - 106.0) < 2.0
        assert abs(ext[2] - 160.0) < 2.0
