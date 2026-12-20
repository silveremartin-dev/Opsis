"""Opsis — Autonomous Monocular Video-to-3D Object Discovery & Reconstruction."""

from opsis.gemini_3d_builder import (
    assemble_cad_parts_to_obj,
    generate_3d_cad_with_gemini,
)
from opsis.grounded_sam2_detector import (
    estimate_metric_intrinsics_depth_pro,
    estimate_per_object_metric_depths,
)
from opsis.hoi_contact_refiner import refine_hoi_contact_poses
from opsis.mesh_qa import audit_reconstructed_object_3d
from opsis.metric_scale_graph import ScaleNodeInput, solve_scene_relative_scales
from opsis.multiview_geometry import (
    MultiViewGeometryResult,
    ViewPoseEstimate,
    estimate_multiview_orbit_geometry,
    order_crops_for_six_face_baking,
)
from opsis.object_3d_plugins import (
    reconstruct_object_3d_multiview,
    reconstruct_object_3d_with_plugins,
)
from opsis.object_mesh_3d_gen import export_coacd_collision_parts
from opsis.object_solver import (
    ObjectObservation,
    ObjectTrack,
    apply_lifecycle_gated_sdf,
    arbitrate_metric_object_dims,
    bake_multiview_texture_onto_obj,
    discover_scene_object_tracks,
    harvest_multiview_crops,
)
from opsis.scene_object_registry import (
    DynamicSceneObjectRegistry,
    SceneObjectRecord,
    _semantic_object_family,
    infer_role_and_function,
)
from opsis.segmentation_backends import (
    compute_semantic_hand_mask,
    refine_object_cutout_rgba,
)
from opsis.video_tracker import track_batch_continuously
from opsis.visual_object_identifier import (
    VisualObjectIdentifier,
    build_multiview_contact_sheet,
)
from opsis.visual_reid import (
    compute_object_visual_embedding,
    cosine_similarity,
    reidentify_objects_multimodal,
)
from opsis.praxis_bridge import (
    export_praxis_object_pack,
    load_opsis_object_pack,
)
from opsis.web_physical_grounding import PhysicalObjectSpec, PhysicalSpecResolver

__all__ = [
    "ObjectObservation",
    "ObjectTrack",
    "apply_lifecycle_gated_sdf",
    "arbitrate_metric_object_dims",
    "bake_multiview_texture_onto_obj",
    "discover_scene_object_tracks",
    "harvest_multiview_crops",
    "MultiViewGeometryResult",
    "ViewPoseEstimate",
    "estimate_multiview_orbit_geometry",
    "order_crops_for_six_face_baking",
    "compute_object_visual_embedding",
    "cosine_similarity",
    "reidentify_objects_multimodal",
    "ScaleNodeInput",
    "solve_scene_relative_scales",
    "refine_hoi_contact_poses",
    "compute_semantic_hand_mask",
    "refine_object_cutout_rgba",
    "reconstruct_object_3d_with_plugins",
    "reconstruct_object_3d_multiview",
    "export_coacd_collision_parts",
    "estimate_metric_intrinsics_depth_pro",
    "estimate_per_object_metric_depths",
    "audit_reconstructed_object_3d",
    "build_multiview_contact_sheet",
    "DynamicSceneObjectRegistry",
    "SceneObjectRecord",
    "infer_role_and_function",
    "VisualObjectIdentifier",
    "export_praxis_object_pack",
    "load_opsis_object_pack",
    "PhysicalObjectSpec",
    "PhysicalSpecResolver",
]
