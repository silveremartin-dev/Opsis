# Opsis: Monocular Video-to-3D Object Discovery & Metric Scanner

[![Open Object Extraction in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Opsis/blob/main/notebooks/opsis_object_extraction_gpu.ipynb)

**Opsis** *(from Greek ὄψις — vision, perception)* is an autonomous, practical integration engine that turns raw monocular videos (YouTube URLs or local MP4s — **with or without hands**, **with or without hard scene cuts**) into **metric, multi-view textured 3D object assets** (`.obj`, `.mtl`, `.png`, `objects_manifest.json`).

Opsis is both:
* a **standalone open-source tool** for anyone who wants to discover, identify, measure, and extract 3D objects from everyday videos, and
* the dedicated **3D Object Solver** companion to [**Praxis**](https://github.com/silveremartin-dev/Praxis) (*Opsis* perceives and models the physical objects; *Praxis* learns bimanual manipulation and humanoid robot policies).

---

## Core Design Principles

1. **Pragmatic Integration of Best-in-Class Bricks**:
   Instead of reinventing a single research algorithm from scratch, Opsis combines complementary open-source SOTA bricks into a reliable end-to-end tool:
   * **0-Cut Multi-Shot Decomposition**: A raw video containing hard scene cuts is treated as an ordered sequence of continuous **0-cut shots**. Objects are discovered inside each shot and **re-identified across cuts** so the same physical object appearing in multiple shots contributes more viewing angles.
   * **Optional Hands Mode (`Video contains hands` / `--has-hands` vs `--no-hands`)**:
     * **Hands ON**: Automatically masks out human skin/hands from object crops, tracks object-hand contact lifecycles (`[frame_appear, frame_disappear]`), and uses the invariant adult human palm (`~86 mm`) as a **universal metric scale ruler**.
     * **Hands OFF**: Runs pure object-centric discovery for turntable spins, product showcases, or camera-orbit walkarounds.
   * **Multi-Frame Multi-Angle Harvesting + Camera-Motion Inversion**:
     When an object rotates in front of a fixed camera (or a camera orbits a fixed object), Opsis harvests 4–6 sharpest, least-occluded viewpoints across the video — paving the way for feed-forward multi-view geometry (**VGGT / MASt3R**) and **6-face photographic texture baking** instead of single-image hallucination.
   * **Order-of-Magnitude Scale Grounding + Web Specs**:
     Cross-checks VLM/web manufacturer dimensions (**Florence-2 + Gemini Vision + Web Grounding**) against the physical scale observed in the video (hand-ruler / grasp span). If the text prior agrees within `±45%`, the exact manufacturer spec is kept; if it disagrees wildly (e.g. confusing a `200 mm` unboxing box with a `91 mm` knife), the visual metric measurement overrides automatically.
   * **Single Best 3D Generator (`Hunyuan3D-2mini`, with `SF3D` fallback)**:
     Fast, clean 3D mesh reconstruction without redundant multi-engine overhead.

---

## Opsis Studio — 3-Pane Interactive 2D/3D Object Laboratory

Opsis Studio provides a lightweight, focused 3-pane web inspector (`http://127.0.0.1:8065`):
* **Header Bar**: Clip switcher, YouTube source link, **`Video contains hands`** checkbox, global **`Quarantine`** dropdown, and **`? Help & About`**.
* **Left Pane**: `Video & Objects` (synchronized video + 2D bbox overlay + live Scan button) | `Scene & Cuts` (0-cut continuity & multi-cut info) | **`Object Infos`** (interactive 3-button mouse 3D previews for every extracted object).
* **Center Pane**: Three.js 3D viewport with floating **3D object labels** and double-click camera reset.
* **Right Pane**: Metric scale & VLM audit + one-click **3D Objects Bundle (`.zip`: `.obj` + `.mtl` + `.png` + metadata)** export.

### Live Studio Showcase

| Video & 3D Object Viewport (`Video contains hands` + 3D Labels) | `Object Infos` Interactive 3D Previews & Metric Scale Audit |
| :---: | :---: |
| ![Opsis Studio — Video & Objects](docs/images/opsis_studio_video_objects.jpg) | ![Opsis Studio — Object Infos](docs/images/opsis_studio_object_infos.jpg) |

### Launch Opsis Studio
* **Windows**: Double-click `start_web_browser.bat`
* **Linux / macOS**: Run `./start_web_browser.sh`
* **Python CLI**:
```bash
python src/studio/run.py 8065
```

---

## Headless Batch CLI (`scripts/opsis_cli.py`)

```bash
# 1. YouTube URL containing hands (auto-slices cuts, re-IDs objects across cuts, uses 86mm palm ruler)
python scripts/opsis_cli.py process "https://www.youtube.com/watch?v=StZCIDBKI-A" --has-hands --out-dir ./opsis_out

# 2. Hand-free local product / turntable video (with automatic multi-cut slicing)
python scripts/opsis_cli.py process --mp4 product_tour.mp4 --no-hands --slice-cuts --out-dir ./opsis_out
```

---

## Roadmap & SOTA Bricks Integration

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the full architecture roadmap, including:
* **VGGT / MASt3R** feed-forward camera-motion / object-rotation inversion from multi-frame masked crops
* **EasyHOI / HOLD** contact-constrained hand-object pose refinement (when `has_hands = True`)
* Cross-cut visual + semantic object re-identification across multi-shot YouTube videos
* Direct plug-and-play export back into **Praxis**

---

## Repository Structure

```text
Opsis/
├── AGENTS.md                              # Engineering directives & metric invariants
├── README.md                              # Project overview & quickstart
├── requirements.txt                       # Core Python dependencies
├── start_web_browser.bat / .sh            # One-click Opsis Studio launchers (port 8065)
├── docs/
│   └── ROADMAP.md                         # Core concepts, multi-cut Re-ID & VGGT/EasyHOI roadmap
├── notebooks/
│   └── opsis_object_extraction_gpu.ipynb  # Colab GPU batch video -> 3D object extractor
├── scripts/
│   └── opsis_cli.py                       # Headless Video-to-3D-Object CLI (--has-hands / --no-hands)
├── src/
│   ├── ingestion/                         # 0-cut shot slicer & 5-gate input validator
│   ├── pose_extraction/                   # Object Solver, Hunyuan3D/SF3D, SAM-2, multi-view baker
│   ├── dynamics/                          # Florence-2, Gemini Vision, Web physical grounding, Scene Registry
│   └── studio/                            # Opsis Studio FastAPI backend & 3-pane Three.js frontend
└── tests/                                 # Unit test suite
```

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE).
