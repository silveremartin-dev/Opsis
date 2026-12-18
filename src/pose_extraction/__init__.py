"""Opsis 3D object discovery, multi-view reconstruction, and 6-DoF tracking."""

from src.pose_extraction.object_solver import (
    ObjectObservation,
    ObjectTrack,
    apply_lifecycle_gated_sdf,
    arbitrate_metric_object_dims,
    bake_multiview_texture_onto_obj,
    discover_scene_object_tracks,
    harvest_multiview_crops,
)

__all__ = [
    "ObjectObservation",
    "ObjectTrack",
    "apply_lifecycle_gated_sdf",
    "arbitrate_metric_object_dims",
    "bake_multiview_texture_onto_obj",
    "discover_scene_object_tracks",
    "harvest_multiview_crops",
]
