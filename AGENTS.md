# AGENTS.md — Engineering Directives for Opsis

1. **Core Scope**: Opsis is an autonomous **Monocular Video-to-3D-Object** integration engine. It extracts, identifies, scales, and reconstructs 3D rigid objects from raw videos (YouTube or local MP4), both **with hands** (`has_hands=True`) and **without hands** (`has_hands=False`).
2. **0-Cut Shot Invariant**: Any video containing hard scene cuts must be decomposed into continuous 0-cut shots (`AutomatedVideoSlicer`) before object tracking; matching objects across cuts are merged via cross-cut Re-ID.
3. **Metric Scale Grounding**: Never trust blind catalog text overrides when they contradict visual scale. Always arbitrate VLM/web dimensions against observed visual scale (`arbitrate_metric_object_dims`).
4. **Single Primary 3D Generator**: Use `Hunyuan3D-2mini` as the primary 3D mesh generator (with `SF3D` strictly as fallback), enhanced by multi-angle crop harvesting and 6-face texture baking.
5. **Strict English Documentation**: All docs, comments, schemas, and commit messages MUST be in English.
6. **Generic `src/` & Mirrored `tests/`**: Keep `src/` 100% video-agnostic with zero hardcoded scene constants; mirror tests under `tests/`.
