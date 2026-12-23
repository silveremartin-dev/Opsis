# Opsis: Monocular Video-to-3D Object Discovery & Metric Scanner

[![Open Object Extraction in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Opsis/blob/main/notebooks/opsis_object_extraction_gpu.ipynb)

**Opsis** *(from Greek ὄψις — vision, perception)* is an autonomous, pragmatic **Monocular Video-to-3D-Object** integration engine packaged as an installable Python library (`opsis`), a headless batch CLI, a GPU Colab extractor, and a 3-pane interactive WebGL Studio. It turns raw monocular videos (YouTube URLs or local MP4s — **with or without hands**, **with or without hard scene cuts**) into **metric, multi-view textured 3D object assets** (`.obj`, `.mtl`, `.png`, `*_collision.obj`, `objects_manifest.json`).

Opsis is both:
* a **standalone open-source tool** for anyone who wants to discover, identify, measure, and extract 3D objects from everyday videos, and
* the dedicated **3D Object Perception & Reconstruction foundation** for [**Praxis**](https://github.com/silveremartin-dev/Praxis) (*Opsis* perceives and models the physical objects; *Praxis* learns bimanual manipulation and humanoid robot policies).

---

## Opsis Studio — Live 3-Pane Interface Showcase

Opsis Studio (`http://127.0.0.1:8065`) lets you inspect synchronized video + 2D bounding boxes, rotate every reconstructed metric 3D object with interactive 3-button previews, compare all **6 competing 3D solvers** live, and browse/export the cross-video **Canonical 3D Object Library**:

| Synchronized Video & 3D Object Viewport (Floating Labels + Shared Depth Plane) | `Objects Infos` — Interactive 3D Turntable Previews & Live 6-Solver Selector |
| :---: | :---: |
| ![Opsis Studio — Video & Objects](docs/images/opsis_studio_video_objects.jpg) | ![Opsis Studio — Object Infos](docs/images/opsis_studio_object_infos.jpg) |

### Textured 3D Reconstruction Gallery (Canonical Object Library)

Real metric, UV-textured 3D assets reconstructed from raw monocular YouTube videos (`Hunyuan3D-2mini` + 6-face photographic texture bake, decimated to ≤ 16k triangles with CoACD collision hulls):

![Opsis Textured 3D Reconstruction Gallery](docs/images/opsis_textured_3d_gallery.png)

---

## 6-Solver End-to-End Video Processing Benchmark (30 s Video, 3 Objects)

Benchmarked across **20 curated YouTube clips (62 scene objects, 291 scored 3D variants)** via [`scripts/benchmark_6_solvers_timing.py`](scripts/benchmark_6_solvers_timing.py) ([`docs/benchmarks/opsis_6_solvers_timing.json`](docs/benchmarks/opsis_6_solvers_timing.json)). Timings include **all shared video stages** (1-FPS decode, 1-call Gemini Vision discovery, SAM-2.1 tracking, 6-face UV bake, `pyfqmr` decimation, `CoACD` hulls, Auto-QA) + per-object 3D generation:

| 3D Solver | Hardware / VRAM | Per-Object Gen (L4 / T4) | **Full 30 s Video (L4)** | **Full 30 s Video (T4)** | Mean Auto-QA | Mean Triangles | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hunyuan3D-2mv / 2mini** | GPU (`8.5 GB`) | `18.5 s` / `42.0 s` | **`82.6 s` (~1.4 min)** | `160.6 s` (~2.7 min) | **`0.748`** | `19,299` | **Primary Default (`duo`)** |
| **TripoSG** | GPU (`7.2 GB`) | `14.0 s` / `31.0 s` | **`69.1 s` (~1.2 min)** | `127.6 s` (~2.1 min) | `0.610` | `16,005` | **Co-Primary (`duo`)** |
| **InstantMesh (EasyHOI)** | GPU (`9.8 GB`) | `24.0 s` / `55.0 s` | **`99.1 s` (~1.7 min)** | `199.6 s` (~3.3 min) | `0.603` | `14,884` | Optional (`all_models`) |
| **TripoSR / SF3D** | GPU (`4.5 GB`) | `1.8 s` / `3.5 s` | **`32.5 s`** | `45.1 s` | `0.605` | `14,485` | Ultra-Fast Fallback |
| **Gemini 3D CAD (Multi-View)** | Cloud API (`0 GB`) | `5.5 s` / `5.5 s` | **`43.6 s`** | `51.1 s` | **`0.753`** | `451` | Prismatic / Occluded Fallback |
| **Sculpted Silhouette** | Local CPU (`0 GB`) | `0.25 s` / `0.25 s` | **`27.9 s`** | `35.4 s` | `0.771`* | `10,349` | Offline CPU Baseline |
| **`duo` Default (`Hunyuan3D + TripoSG`)** | GPU (`8.5 GB` peak) | `32.5 s` / `73.0 s` | **`124.6 s` (~2.1 min)** | `253.6 s` (~4.2 min) | **Best of both** | `≤ 16,000` | **Production Default** |

*\*Sculpted Silhouette carries a `-0.18` ranking penalty so 2.5D reliefs never override true 360° GPU meshes. Visual comparison of all 6 generators:*

![Opsis 6-Model 3D Benchmark Contact Sheet](docs/images/opsis_3d_contact_sheet.png)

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
* **Lean SOTA 3D Engine (`duo` default: `Hunyuan3D-2mini` + `TripoSG`) & Optional Full Benchmark (`all_models`) + MuJoCo Prep**:
  * **`duo` (default)**: Runs **Hunyuan3D-2mini** and **TripoSG** model-by-model on the cleanest SAM-2 cutouts (each serving as mutual fallback/competitor, isotropic uniform scaling, per-model persistent caching), grades both with **3D Auto-QA** (`opsis/mesh_qa.py`), and promotes the winner in Opsis Studio.
  * **`all_models` (optional benchmark)**: Runs all 7 integrated 3D models (`Hunyuan3D-2mv/2mini`, `TripoSG`, `InstantMesh`, `TripoSR/SF3D`, `TRELLIS`, `Gemini 3D CAD`, `Sculpted Silhouette`) side-by-side with per-model caching.
  * **`hunyuan3d` / `triposg` / `gemini3d` / `hybrid` / `compare`**: Individual or hybrid routing modes remain available via `--object-3d-plugin`.
  * All modes run `pyfqmr` decimation (≤ 16,000 triangles), fast `CoACD` convex hull export (`*_collision.obj`), **shared metric scene-depth plane alignment** for interacting objects, and persistent **local + Colab chunked stage caching** (`data/clip_cache/` or `MyDrive/Developpement/Opsis_Clip_Cache`).

---

## Opsis Studio — 3-Pane Interactive 2D/3D Object Laboratory

Opsis Studio provides a lightweight, focused 3-pane web inspector (`http://127.0.0.1:8065`):
* **Header Bar**: Clip switcher, YouTube source link, **`📚 Library (N)`** Cross-Video Canonical 3D Object Library modal (with search, family filters, source video links, `.obj` preview, and one-click **`⬇ Praxis Pack (.zip)`** export + `/api/library/lookup?q=...`), global **`Quarantine`** dropdown, and **`? Help & About`**.
* **Left Pane**: `Video & Objects` (synchronized video + live active objects + toggleable 2D bbox overlay) | `Scene Info` (`Hands Detected in Scene`, YouTube link, **Camera Optics & Depth Priors**, Quarantine reasons) | **`Objects Infos`** (interactive 3-button mouse 3D previews, per-object **`3D Model:` scored dropdown** switching live between `Hunyuan3D-2mini`, `TripoSG`, `TripoSR/SF3D`, `Gemini 3D CAD`, and `Silhouette`, exact **Gemini Flash model version**, and `[frame_appear, frame_disappear]` ranges).
* **Center Pane**: Three.js 3D viewport with floating **3D object labels**, Raycaster click-to-identify, auto-framed camera distance, and **camera-consistent shared metric depth plane** so interacting objects (e.g., key approaching padlock) stay aligned in 3D.
* **Right Pane**: Metric scale, **Gemini Model** & **3D Engine** audit + one-click per-shot / all-scenes **3D Objects Bundle (`.zip`)** export.

### Launch Opsis Studio & Download Full 20-Clip Demo Corpus

* **Instant 3-Clip Showcase (included in Git)**: A fresh `git clone` already contains **3 ready-to-play clips** (*PS5 DualSense Edge*, *Victorinox Club Knife*, *American Lock 1100*) with trajectories and textured 3D meshes so Opsis Studio launches immediately with zero setup.
* **Full 20-Clip / 49-Object Corpus (GitHub Release [`v1.0-demo-corpus`](https://github.com/silveremartin-dev/Opsis/releases/tag/v1.0-demo-corpus), `316.7 MB`)**: Download and extract all 20 YouTube clips, multi-model 3D meshes, CoACD collision hulls, and the Phase 8 Canonical 3D Object Library in one command:
```bash
python scripts/download_demo_bundle.py
```
*(Optional flags: `--tag v1.0-demo-corpus`, `--dest <folder>`)*

* **Start Opsis Studio**:
  * **Windows**: Double-click `start_web_browser.bat`
  * **Linux / macOS**: Run `./start_web_browser.sh`
  * **Python CLI**:
```bash
python src/studio/run.py 8065
```
Then open **`http://127.0.0.1:8065`** in your browser.

---

## Headless Batch CLI & Benchmarks

```bash
# 1. Install Opsis as a reusable Python package (also used by Praxis)
pip install -e .

# 2. YouTube URL containing hands (auto-slices cuts, re-IDs objects across cuts, uses 86mm palm ruler)
python scripts/opsis_cli.py process "https://www.youtube.com/watch?v=StZCIDBKI-A" --has-hands --use-gpu --out-dir ./opsis_out

# 3. Hand-free local product / turntable video (with automatic multi-cut slicing)
python scripts/opsis_cli.py process --mp4 product_tour.mp4 --no-hands --slice-cuts --out-dir ./opsis_out

# 4. Query or export from the Phase 8 Canonical 3D Object Library (for Praxis or external tools)
python scripts/opsis_cli.py library --sync
python scripts/opsis_cli.py library --lookup "American Lock 1100"
python scripts/opsis_cli.py library --export-zip american_lock_1100_red_padlock

# 5. Run the reproducible Opsis benchmark suite & unit tests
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
