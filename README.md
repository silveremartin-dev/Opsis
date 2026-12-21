# Opsis: Monocular Video-to-3D Object Discovery & Metric Scanner

[![Open Object Extraction in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Opsis/blob/main/notebooks/opsis_object_extraction_gpu.ipynb)

**Opsis** *(from Greek ὄψις — vision, perception)* is an autonomous, pragmatic **Monocular Video-to-3D-Object** integration engine packaged as an installable Python library (`opsis`), a headless batch CLI, a GPU Colab extractor, and a 3-pane interactive WebGL Studio. It turns raw monocular videos (YouTube URLs or local MP4s — **with or without hands**, **with or without hard scene cuts**) into **metric, multi-view textured 3D object assets** (`.obj`, `.mtl`, `.png`, `*_collision.obj`, `objects_manifest.json`).

Opsis is both:
* a **standalone open-source tool** for anyone who wants to discover, identify, measure, and extract 3D objects from everyday videos, and
* the dedicated **3D Object Perception & Reconstruction foundation** for [**Praxis**](https://github.com/silveremartin-dev/Praxis) (*Opsis* perceives and models the physical objects; *Praxis* learns bimanual manipulation and humanoid robot policies).

---

## Documentation Hub

* **[System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Full 7-stage pipeline diagram, cascading SOTA brick matrix, package layout, and Praxis integration bridge.
* **[Benchmarks (`docs/BENCHMARK.md`)](docs/BENCHMARK.md)** — Reproducible Opsis benchmarks (`scripts/benchmark_opsis.py`): **10.2×** metric scale error reduction (`76.3% → 7.5%`), **99.2%** HOI fingertip penetration reduction, **>90%** dimensional accuracy across 36 real Hunyuan3D/SF3D assets, and 0 cross-video false Re-ID merges.
* **[Sources & Provenance (`docs/SOURCES_AND_PROVENANCE.md`)](docs/SOURCES_AND_PROVENANCE.md)** — Full attribution and licensing for the curated YouTube corpus, foundation models, and open-source libraries.
* **[Roadmap (`docs/ROADMAP.md`)](docs/ROADMAP.md)** — Completed milestones and upcoming Praxis bridge refinements.

---

## Core Design Principles & Integrated SOTA Stack

Instead of reinventing a single research algorithm from scratch, Opsis pragmatically integrates complementary open-source SOTA bricks into a cascading, zero-hard-failure end-to-end pipeline:

* **0-Cut Multi-Shot Decomposition + Cross-Cut Re-ID (`DINOv2` + HSV/Lab + Scale Consistency)**:
  A raw video containing hard scene cuts is decomposed by `AutomatedVideoSlicer` into continuous **0-cut shots** (1 scene = 0 cuts). Physical objects are matched across shots of the same parent video via `reidentify_objects_multimodal` (`opsis/visual_reid.py`), strictly isolated per parent video so unrelated clips never collide.
* **Optional Hands Mode (`--has-hands` vs `--no-hands`) + Semantic Hand Masking**:
  * **Hands ON**: Uses 2D hand landmark convex hulls / **MediaPipe Hands** (`opsis/segmentation_backends.py`) to exclude human hands from object crops, tracks exact `[frame_appear, frame_disappear]` lifecycles, uses the adult palm (`~86 mm`) as a metric ruler, and refines hand-object contact via **EasyHOI / HOLD** priors (`opsis/hoi_contact_refiner.py`).
  * **Hands OFF**: Completely disables hand/skin subtraction so warm-colored rigid objects (wood, cardboard, brass, gold) are preserved intact on turntables or camera walkarounds.
* **Full-Video 1-FPS Gemini Vision Discovery (`gemini-3.5-flash-lite`) + YouTube oEmbed Titles**:
  Sends the entire shot at **1 frame per second** in a single multimodal Gemini request (with automatic YouTube oEmbed title context and hard-cut detection) to return every distinct physical object's exact brand/model name, per-second `box_2d`, true `[frame_appear, frame_disappear]` presence intervals, and realistic metric dimensions.
* **Continuous Frame-by-Frame Tracking (`opsis/video_tracker.py` — `SAM-2.1` + Optical Flow)**:
  Propagates Gemini's confirmed detections continuously across every frame within each cut-free presence interval (with semantic hand exclusion when `--has-hands` is active) to produce synchronized 2D/3D trajectories and clean multi-angle cutouts.
* **Multi-View Camera-Motion / Object-Rotation Inversion (`VGGT-1B` → `MASt3R` → `OpenCV SfM`)**:
  Harvests 4–6 sharpest, least-occluded viewpoints as an object rotates, recovers relative virtual camera orbit poses (`opsis/multiview_geometry.py`), and drives **pose-aware 6-face photographic texture baking**.
* **Global Relative Metric Scale Graph (`opsis/metric_scale_graph.py`)**:
  Jointly solves the metric dimensions of **all co-visible objects** via weighted log-linear least squares combining Gemini/Web product specs (protected against close-up distortion), Depth-Pro per-object depths, and co-visible pixel size ratios.
* **Multi-Model 3D Mesh Competition (`all_models` | `hunyuan3d` | `gemini3d` | `hybrid` | `compare`) + MuJoCo Prep**:
  * **`all_models` (Colab default)**: Runs **model-by-model** across the entire batch (`Hunyuan3D-2mv/2mini`, `TripoSG`, `TripoSR/SF3D`, `InstantMesh`, `TRELLIS`, `Gemini 3D CAD`, `Sculpted Silhouette`) on the cleanest SAM-2 cutouts (isotropic uniform scaling, zero VRAM/CPU OOM), grades every mesh with **3D Auto-QA** (`opsis/mesh_qa.py`), promotes the best model automatically, and exposes **all variants + % scores** in Opsis Studio's **`3D Model:`** dropdown.
  * **`hunyuan3d`**: `Hunyuan3D-2mv` (≥ 18 GB VRAM) → `Hunyuan3D-2mini` → `SF3D/TripoSR` on clean SAM-2 cutouts.
  * **`gemini3d`**: Procedural connected `Y-up` CAD via **`gemini-3.5-flash-lite`** (`opsis/gemini_3d_builder.py`, zero GPU, ≤ 16k faces) + 6-face photographic texture bake.
  * **`hybrid` / `compare`**: Routes geometric/prismatic objects (boxes, cases, bottles, scales) to `gemini3d` and organic/mechanical objects to `Hunyuan3D`, or compares both side-by-side.
  * All modes run `pyfqmr` decimation (≤ 16,000 triangles), fast `CoACD` convex hull export (`*_collision.obj`), **shared metric scene-depth plane alignment** for interacting objects, and persistent **local + Colab chunked stage caching** (`data/clip_cache/` or `MyDrive/Developpement/Opsis_Clip_Cache`).

---

## Opsis Studio — 3-Pane Interactive 2D/3D Object Laboratory

Opsis Studio provides a lightweight, focused 3-pane web inspector (`http://127.0.0.1:8065`):
* **Header Bar**: Clip switcher, YouTube source link, global **`Quarantine`** dropdown, and **`? Help & About`**.
* **Left Pane**: `Video & Objects` (synchronized video + live active objects + toggleable 2D bbox overlay) | `Scene Info` (`Hands Detected in Scene`, YouTube link, **Camera Optics & Depth Priors**, Quarantine reasons) | **`Objects Infos`** (interactive 3-button mouse 3D previews, per-object **`3D Model:` scored dropdown** switching live between `Hunyuan3D-2mini`, `TripoSG`, `TripoSR/SF3D`, `Gemini 3D CAD`, and `Silhouette`, exact **Gemini Flash model version**, and `[frame_appear, frame_disappear]` ranges).
* **Center Pane**: Three.js 3D viewport with floating **3D object labels**, Raycaster click-to-identify, auto-framed camera distance, and **camera-consistent shared metric depth plane** so interacting objects (e.g., key approaching padlock) stay aligned in 3D.
* **Right Pane**: Metric scale, **Gemini Model** & **3D Engine** audit + one-click per-shot / all-scenes **3D Objects Bundle (`.zip`)** export.

### Live Studio Showcase

| Video & 3D Object Viewport (Synchronized 2D/3D + Floating Labels) | `Objects Infos` Interactive 3D Previews & Multi-Model Selector |
| :---: | :---: |
| ![Opsis Studio — Video & Objects](docs/images/opsis_studio_video_objects.jpg) | ![Opsis Studio — Object Infos](docs/images/opsis_studio_object_infos.jpg) |

### Multi-Model 3D Reconstruction Contact Sheet (8 Clips / 19 Objects)

Side-by-side comparison of **5 competing 3D generators** (`Hunyuan3D-2mini`, `TripoSG`, `TripoSR / SF3D`, `Gemini 3D CAD`, `Sculpted Silhouette`) automatically scored by **3D Auto-QA** (`★` = default winner promoted in Opsis Studio):

![Opsis Multi-Model 3D Contact Sheet](docs/images/opsis_3d_contact_sheet.png)

### Launch Opsis Studio
* **Windows**: Double-click `start_web_browser.bat`
* **Linux / macOS**: Run `./start_web_browser.sh`
* **Python CLI**:
```bash
python src/studio/run.py 8065
```

---

## Headless Batch CLI & Benchmarks

```bash
# 1. Install Opsis as a reusable Python package (also used by Praxis)
pip install -e .

# 2. YouTube URL containing hands (auto-slices cuts, re-IDs objects across cuts, uses 86mm palm ruler)
python scripts/opsis_cli.py process "https://www.youtube.com/watch?v=StZCIDBKI-A" --has-hands --use-gpu --out-dir ./opsis_out

# 3. Hand-free local product / turntable video (with automatic multi-cut slicing)
python scripts/opsis_cli.py process --mp4 product_tour.mp4 --no-hands --slice-cuts --out-dir ./opsis_out

# 4. Run the reproducible Opsis benchmark suite & unit tests
python scripts/benchmark_opsis.py
pytest -v
```

---

## Repository Structure

```text
Opsis/
├── AGENTS.md                              # Engineering directives & metric invariants
├── pyproject.toml                         # Installable `opsis` library packaging
├── README.md                              # Project overview & quickstart
├── requirements.txt                       # Core Python dependencies
├── start_web_browser.bat / .sh            # One-click Opsis Studio launchers (port 8065)
├── opsis/                                 # Canonical installable Python library (SOTA bricks)
├── docs/
│   ├── ARCHITECTURE.md                    # 7-stage pipeline, SOTA brick matrix & Praxis bridge
│   ├── BENCHMARK.md                       # Reproducible quantitative Opsis benchmarks
│   ├── SOURCES_AND_PROVENANCE.md          # Corpus, foundation model & library attribution
│   ├── ROADMAP.md                         # Milestones & evolution
│   └── benchmarks/                        # Machine-readable benchmark JSON outputs
├── notebooks/
│   └── opsis_object_extraction_gpu.ipynb  # Autonomous Colab GPU extractor (`MyDrive/Developpement/Opsis_*`)
├── scripts/
│   ├── opsis_cli.py                       # Headless Video-to-3D-Object CLI (--has-hands / --no-hands)
│   └── benchmark_opsis.py                 # Reproducible Opsis benchmark runner
├── src/
│   ├── ingestion/                         # 0-cut shot slicer & 5-gate input validator
│   └── studio/                            # Opsis Studio FastAPI backend & 3-pane Three.js frontend
└── tests/                                 # Mirrored pytest unit test suite
```

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE).
