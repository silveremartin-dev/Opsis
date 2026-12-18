"""Opsis visual object identification, physical grounding, and dynamic scene registry."""

from src.dynamics.web_physical_grounding import PhysicalObjectSpec, PhysicalSpecResolver
from src.dynamics.scene_object_registry import DynamicSceneObjectRegistry, SceneObjectRecord
from src.dynamics.visual_object_identifier import VisualObjectIdentifier

__all__ = [
    "PhysicalObjectSpec",
    "PhysicalSpecResolver",
    "DynamicSceneObjectRegistry",
    "SceneObjectRecord",
    "VisualObjectIdentifier",
]
