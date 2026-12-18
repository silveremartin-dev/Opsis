"""Opsis — Autonomous Monocular Video-to-3D Object Discovery & Reconstruction."""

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
from opsis.web_physical_grounding import PhysicalObjectSpec, PhysicalSpecResolver

__all__ = [
    "ObjectObservation",
    "ObjectTrack",
    "apply_lifecycle_gated_sdf",
    "arbitrate_metric_object_dims",
    "bake_multiview_texture_onto_obj",
    "discover_scene_object_tracks",
    "harvest_multiview_crops",
    "DynamicSceneObjectRegistry",
    "SceneObjectRecord",
    "infer_role_and_function",
    "VisualObjectIdentifier",
    "PhysicalObjectSpec",
    "PhysicalSpecResolver",
]
