"""Unit tests for 3D Auto-QA (`opsis/mesh_qa.py`) and multi-view 3D silhouette fallback."""

import os
import tempfile

import numpy as np
import trimesh

from opsis.mesh_qa import audit_reconstructed_object_3d
from opsis.object_3d_plugins import reconstruct_object_3d_multiview


def test_audit_reconstructed_object_3d_certifies_accurate_mesh():
    with tempfile.TemporaryDirectory() as td:
        obj_p = os.path.join(td, "box.obj")
        mesh = trimesh.creation.box(extents=[100.0, 50.0, 80.0])
        mesh.export(obj_p)

        ref_rgba = np.full((80, 100, 4), 255, dtype=np.uint8)
        audit = audit_reconstructed_object_3d(
            obj_path=obj_p,
            target_dims_mm=[100.0, 50.0, 80.0],
            multiview_coverage=0.75,
            reference_crop_rgba=ref_rgba,
        )
        assert audit["status"] == "CERTIFIED"
        assert audit["filter_score"] >= 0.85
        assert audit["checks"]["watertight"] is True
        assert audit["checks"]["dim_accuracy"] >= 0.99


def test_audit_reconstructed_object_3d_missing_mesh_returns_review():
    audit = audit_reconstructed_object_3d(obj_path=None, target_dims_mm=[60.0, 40.0, 60.0], multiview_coverage=0.5)
    assert audit["status"] == "REVIEW"
    assert audit["mesh_present"] is False


def test_reconstruct_object_3d_multiview_falls_back_cleanly_to_sculpted_mesh():
    with tempfile.TemporaryDirectory() as td:
        out_obj = os.path.join(td, "test_obj.obj")
        crop = np.zeros((96, 96, 4), dtype=np.uint8)
        crop[16:80, 20:76, :3] = (180, 60, 40)
        crop[16:80, 20:76, 3] = 255

        built, backend = reconstruct_object_3d_multiview(
            crops_rgba=[crop],
            target_dims_mm=[80.0, 30.0, 90.0],
            out_obj_path=out_obj,
            object_name="Generic Uncatalogued Item",
            plugin_mode="hunyuan3d",
            allow_silhouette_fallback=True,
        )
        assert built is not None and os.path.isfile(built)
        assert backend == "tier2_sculpted_silhouette"
