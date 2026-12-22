# Opsis System Architecture

**Opsis** is an autonomous, pragmatic **Monocular Video-to-3D-Object** integration engine packaged as an installable Python library (`opsis`), a headless batch CLI (`scripts/opsis_cli.py`), a GPU Colab extractor (`notebooks/opsis_object_extraction_gpu.ipynb`), and a 3-pane interactive web inspector (**Opsis Studio**, `src/studio/`).

Opsis serves both as a **standalone open-source Video-to-3D object scanner** and as the dedicated **3D Object Perception & Reconstruction foundation** for [**Praxis**](https://github.com/silveremartin-dev/Praxis) (*Opsis* perceives, measures, and reconstructs rigid 3D objects; *Praxis* learns bimanual manipulation and humanoid robot policies).

---

## 1. End-to-End 7-Stage Pipeline

```mermaid
flowchart TD
    A["Raw Video Input (YouTube URL or Local MP4)"] --> B["Stage 0: 0-Cut Shot Decomposition (AutomatedVideoSlicer)"]
    B --> C["Stage 1: Full-Video 1-FPS Gemini Vision (gemini-3.5-flash-lite) + YouTube oEmbed Titles"]
    C --> D["Stage 2: Continuous Frame-by-Frame Tracking (SAM-2.1 + LK Optical Flow) & Per-Object Depth-Pro"]
    D --> E["Stage 3: Multi-View Orbit Inversion (VGGT-1B / OpenCV SfM) & Global Relative Metric Scale Graph (WLS)"]
    E --> F["Stage 4: Lean 3D Duo (Hunyuan3D-2mini + TripoSG mutual fallback, or all_models) + Isotropic Scaling + 6-Face Bake + pyfqmr + Fast CoACD"]
    F --> G["Stage 5: Shared Metric Scene Depth Plane, Visibility-Gated 2D/3D Sync, EasyHOI/HOLD Contact Refinement & 3D Auto-QA"]
    G --> H["Stage 6: Cross-Cut Re-ID (DINOv2), Per-Model Cache & Phase 8 Canonical 3D Object Library"]
    H --> I["Outputs: .obj/.mtl/.png + *_collision.obj + trajectory.json + Studio Library API & .zip Bundle -> Praxis"]
```

---

## 2. Core Architectural Invariants

1. **1 Scene = 0 Hard Cuts**:
   * Object tracking NEVER crosses a hard camera cut. Any raw video containing scene cuts is decomposed by `AutomatedVideoSlicer` (`src/ingestion/automated_slicer.py`) into continuous 0-cut shots with `±0.15 s` boundary trim.
   * Objects discovered across multiple shots of the same parent video are unified in Stage 6 via multimodal cross-cut Re-ID (`opsis/visual_reid.py`), strictly isolated by parent video ID so unrelated clips can never be merged.
2. **Optional Hands Mode (`has_hands = True | False`)**:
   * **`has_hands = True`**: Activates semantic hand masking (`opsis/segmentation_backends.py` — 2D hand landmark hulls → MediaPipe Hands → YCrCb+HSV fallback), lifecycle tracking (`[frame_appear, frame_disappear]`), the adult human palm metric ruler (`~86 mm`), and EasyHOI/HOLD contact-constrained pose refinement (`opsis/hoi_contact_refiner.py`).
   * **`has_hands = False`**: Disables all hand/skin subtraction (`disabled_no_hands`) so warm-colored rigid objects (wood, cardboard, brass, gold) are preserved intact on turntables or camera-orbit walkarounds.
3. **Never Trust Blind Text Scale Overrides**:
   * Every VLM or web manufacturer dimension prior is arbitrated against observed visual scale (`arbitrate_metric_object_dims`) and jointly optimized across all co-visible objects via the **Global Relative Metric Scale Graph** (`solve_scene_relative_scales` in `opsis/metric_scale_graph.py`).
4. **Cascading SOTA Brick Design (Zero Hard Failures)**:
   * Every GPU foundation brick has a clean, deterministic fallback so the pipeline runs end-to-end on both Colab CUDA GPUs and local CPU machines without silent failures.

---

## 3. Cascading SOTA Brick Matrix

| Pipeline Stage | Primary SOTA Brick (GPU) | Secondary Fallback | Universal CPU/Offline Fallback | Module |
| :--- | :--- | :--- | :--- | :--- |
| **Shot Slicing** | `AutomatedVideoSlicer` (histogram + SSIM cut detection) | — | Same (CPU) | `src/ingestion/automated_slicer.py` |
| **1-FPS Object Discovery** | `Gemini Vision` (`gemini-3.5-flash-lite`, 1-call full video + oEmbed title) | `Florence-2-base` (GPU) | OpenCV motion/contour tracker | `opsis/visual_object_identifier.py` |
| **Continuous Tracking** | `SAM-2.1` (`sam2.1_b`) + Lucas-Kanade Optical Flow | `BiRefNet` / `rembg` + LK | Lucas-Kanade Optical Flow (CPU) | `opsis/video_tracker.py` |
| **Hand Exclusion** | 2D Hand Landmark Convex Hulls | `MediaPipe Hands` | Dual YCrCb + HSV skin mask (`disabled` if `has_hands=False`) | `opsis/segmentation_backends.py` |
| **Camera Optics & Depth** | Apple `Depth-Pro` (multi-keyframe per-object depth) | Frame-0 `Depth-Pro` | Standard pinhole intrinsics | `opsis/grounded_sam2_detector.py` |
| **Multi-View Inversion** | Meta/Oxford `VGGT-1B` | Naver `MASt3R` | OpenCV SIFT/ORB + RANSAC Essential Matrix SfM | `opsis/multiview_geometry.py` |
| **Global Metric Scale** | Protected Gemini/Web Product Specs + Depth-Pro + Co-Visibility WLS Graph | Hand-Ruler Arbitrator | Pinhole + VLM prior | `opsis/metric_scale_graph.py` |
| **3D Mesh Generation** | **`duo` default**: `Hunyuan3D-2mini` + `TripoSG` (model-by-model, mutual fallback, per-model cache) | `InstantMesh` (white-bg UNet), `TripoSR/SF3D`, `TRELLIS` (mesh-only) | `Gemini 3D CAD` (`gemini-3.5-flash-lite`) → Tier-2 Silhouette | `opsis/object_3d_plugins.py`, `opsis/gemini_3d_builder.py` |
| **Canonical Object Library** | Cross-video `CanonicalObjectLibrary` (3-branch intake: video hit / object hit / reconstruct + upgrade) | — | Same (CPU + Studio `/api/library/lookup`) | `opsis/object_library.py` |
| **Mesh Optimization** | `pyfqmr` Fast Quadric Decimation + `CoACD` Convex Hulls | NumPy voxel decimation | Same | `opsis/object_mesh_3d_gen.py` |
| **Texture Baking** | Pose-Aware 6-Face Multi-View UV Atlas | Standard 6-Face UV Atlas | Planar 1:1 UV texture | `opsis/object_solver.py` |
| **6-DoF & HOI Refinement** | `FoundationPose` + EasyHOI/HOLD Contact-SDF Refiner | `solvePnPRansac` + Pinhole Lifter | Smooth keyframe interpolation | `opsis/object_6dof_tracker.py`, `opsis/hoi_contact_refiner.py` |
| **Cross-Cut Re-ID** | `DINOv2` (`facebook/dinov2-small`) + Semantic + Scale | HSV + CIELAB + Shape descriptor | Semantic family (same parent video only) | `opsis/visual_reid.py` |
| **3D Quality Gate** | `audit_reconstructed_object_3d` (Dim Acc + Silhouette IoU + Watertight + Coverage) | — | Same (CPU) | `opsis/mesh_qa.py` |

---

## 4. Package & Repository Layout

```text
Opsis/
├── pyproject.toml                   # Installable `opsis` Python package definition
├── opsis/                           # Canonical, video-agnostic Python library (reused directly by Praxis)
│   ├── __init__.py                  # Public API exports
│   ├── object_solver.py             # Stage 1 discovery, multi-angle harvesting, 6-face baker, lifecycle SDF
│   ├── segmentation_backends.py     # BiRefNet / RMBG-2.0 matting & semantic hand hull masking
│   ├── multiview_geometry.py        # VGGT-1B / MASt3R / OpenCV SfM orbit pose inversion
│   ├── metric_scale_graph.py        # Global log-linear WLS relative metric scale solver
│   ├── visual_object_identifier.py  # 2x2 multi-view contact sheet + Gemini Vision / Google Vision
│   ├── web_physical_grounding.py    # Manufacturer catalog + Wikipedia physical specs
│   ├── florence2_detector.py        # Florence-2 zero-shot periodic object detection
│   ├── scene_object_registry.py     # Multi-object registry, semantic deduplication & lifecycles
│   ├── grounded_sam2_detector.py    # GroundingDINO + multi-keyframe per-object Depth-Pro
│   ├── sam2_object_reconstructor.py # SAM-2 video mask propagation & secondary object 3D builder
│   ├── object_3d_plugins.py         # Lean duo (Hunyuan3D-2mini + TripoSG), InstantMesh, TripoSR/SF3D, TRELLIS, per-model cache
│   ├── object_library.py            # Phase 8 cross-video Canonical 3D Object Library & 3-branch intake API
│   ├── praxis_bridge.py             # Phase 7 zero-friction Opsis -> Praxis object pack exporter
│   ├── object_mesh_3d_gen.py        # pyfqmr quadric decimation, CoACD collision export, Tier-2 relief
│   ├── object_6dof_tracker.py       # FoundationPose / BundleSDF / PnP 6-DoF tracking
│   ├── hoi_contact_refiner.py       # EasyHOI / HOLD contact attraction + SDF non-penetration refiner
│   ├── visual_reid.py               # DINOv2 + HSV/Lab cross-cut Re-ID with parent-video isolation
│   └── mesh_qa.py                   # Quantitative 3D Auto-QA (dim accuracy, triangle silhouette IoU, watertight)
├── src/
│   ├── ingestion/                   # 0-cut video slicer, input validator, inspector
│   ├── studio/                      # FastAPI backend (`server.py`) & 3-pane Three.js UI (`static/index.html`)
│   ├── dynamics/ & pose_extraction/ # Thin compatibility shims delegating to `opsis.*`
├── scripts/
│   ├── opsis_cli.py                 # Headless batch Video-to-3D-Object CLI & Studio `.zip` bundler
│   └── benchmark_opsis.py           # Reproducible Opsis benchmark suite
├── notebooks/
│   └── opsis_object_extraction_gpu.ipynb  # Autonomous Colab GPU extractor (`MyDrive/Developpement/Opsis_*`)
├── docs/
│   ├── ARCHITECTURE.md              # This document
│   ├── BENCHMARK.md                 # Reproducible Opsis benchmark results
│   ├── SOURCES_AND_PROVENANCE.md    # Dataset, model, and library attribution & licenses
│   └── ROADMAP.md                   # Engineering milestones
└── tests/                           # Mirrored pytest unit test suite
```

---

## 5. Integration Bridge with Praxis

Opsis is packaged via `pyproject.toml` (`pip install -e ../Opsis`) so **Praxis** imports `opsis.*` directly with zero code duplication:
* **3D Visual & Collision Meshes**: `data/models/<clip_id>_workpiece.obj` (+ `.mtl`, `.png`, and optional `*_collision.obj` CoACD convex hulls for MuJoCo concave grasping).
* **Grounded Scene Registry**: `scene_objects` metadata (verified metric `[W, D, H]` mm, mass in grams, Coulomb friction, minimum grip force in Newtons, exact `[frame_appear, frame_disappear]` lifecycles, and `yield_audit` QA score).
* **Hand-Object Contact Priors**: `refine_hoi_contact_poses` and `apply_lifecycle_gated_sdf` couple Opsis's 3D objects directly with Praxis's bimanual WiLoR/TemporalLifter hand trajectories.
