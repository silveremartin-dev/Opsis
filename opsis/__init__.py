"""Opsis — Autonomous Monocular Video-to-3D Object Discovery & Reconstruction."""

from opsis.hoi_contact_refiner import refine_hoi_contact_poses
from opsis.metric_scale_graph import ScaleNodeInput, solve_scene_relative_scales
from opsis.multiview_geometry import (
    MultiViewGeometryResult,
    ViewPoseEstimate,
    estimate_multiview_orbit_geometry,
    order_crops_for_six_face_baking,
)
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
from opsis.visual_object_identifier import VisualObjectIdentifier
from opsis.visual_reid import (
    compute_object_visual_embedding,
    cosine_similarity,
    reidentify_objects_multimodal,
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
    "DynamicSceneObjectRegistry",
    "SceneObjectRecord",
    "infer_role_and_function",
    "VisualObjectIdentifier",
    "PhysicalObjectSpec",
    "PhysicalSpecResolver",
]
