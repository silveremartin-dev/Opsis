# Opsis Video-to-3D-Object Benchmark Suite

This document reports reproducible, Opsis-specific quantitative benchmarks covering metric scale grounding, cross-cut visual re-identification, multi-view orbit inversion & texture baking, contact-constrained hand-object pose refinement, and automated 3D mesh quality auditing across real reconstructed YouTube assets.

All metrics are generated directly by [`scripts/benchmark_opsis.py`](../scripts/benchmark_opsis.py) and stored in [`docs/benchmarks/opsis_benchmark_results.json`](benchmarks/opsis_benchmark_results.json).

---

## 1. Global Relative Metric Scale Graph (`opsis/metric_scale_graph.py`)

Evaluates how accurately `solve_scene_relative_scales` recovers the physical dimensions of ungrounded secondary objects co-visible with a hand-ruler or web-anchored primary object across **5 multi-object tabletop scenarios**:

| Scenario | Ground Truth Secondary (mm) | Uncalibrated Prior (mm) | Solved Metric Dim (mm) | Error Before | Error After |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unboxing_box_and_knife` | `91.0` | `60.0` | **`86.6`** | `34.1%` | **`4.8%`** |
| `spray_can_and_jar` | `110.0` | `60.0` | **`103.1`** | `45.5%` | **`6.3%`** |
| `padlock_and_key` | `52.0` | `120.0` | **`57.1`** | `130.8%` | **`9.8%`** |
| `controller_and_dongle` | `45.0` | `100.0` | **`49.2`** | `122.2%` | **`9.3%`** |
| `keyboard_and_mouse` | `118.0` | `60.0` | **`109.4`** | `49.2%` | **`7.3%`** |
| **Mean (5 Scenarios)** | — | — | — | **`76.33%`** | **`7.51%`** |

* **Scale Error Reduction**: **`10.2×`** reduction in mean relative error (`76.33%` → `7.51%`).
* **Average Solver Latency**: **`0.572 ms`** per scene (closed-form weighted log-linear least squares on CPU).

---

## 2. 6-Model 3D Generator Competition, Video Processing Time & 20-Clip Corpus Audit

Across **20 curated YouTube clips** (**62 scene objects**, average **`3.1` objects/clip**, **49 canonical 3D objects** indexed in the Phase 8 `CanonicalObjectLibrary`, **`20 / 20` clips Auto-QA Certified**, `0` quarantined), we benchmarked **6 competing 3D generators** side-by-side on identical SAM-2.1 cutouts (`scripts/benchmark_6_solvers_timing.py` → [`docs/benchmarks/opsis_6_solvers_timing.json`](benchmarks/opsis_6_solvers_timing.json), visual grid in `docs/images/opsis_3d_contact_sheet.png`).

### End-to-End Video Processing Time per 3D Solver (30 s Clip, 3 Objects)

Shared video stages (1-FPS decode + 1-call Gemini Vision discovery + SAM-2.1 tracking + 6-face UV texture bake + `pyfqmr` decimation + `CoACD` collision hulls + Auto-QA) take **`~27 s` on Colab L4** (`~35 s` on T4), plus per-object 3D mesh generation:

| 3D Solver | Hardware / VRAM | Per-Object Gen (L4 / T4) | **Full 30 s Video (L4)** | **Full 30 s Video (T4)** | Mean Auto-QA | Mean Triangles | Role in Opsis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hunyuan3D-2mv / 2mini** | GPU (`8.5 GB`) | `18.5 s` / `42.0 s` | **`82.6 s` (~1.4 min)** | `160.6 s` (~2.7 min) | **`0.748`** | `19,299` | **Primary Default (`duo`)** |
| **TripoSG** | GPU (`7.2 GB`) | `14.0 s` / `31.0 s` | **`69.1 s` (~1.2 min)** | `127.6 s` (~2.1 min) | `0.610` | `16,005` | **Co-Primary (`duo`)** |
| **InstantMesh (EasyHOI)** | GPU (`9.8 GB`) | `24.0 s` / `55.0 s` | **`99.1 s` (~1.7 min)** | `199.6 s` (~3.3 min) | `0.603` | `14,884` | Optional (`all_models`) |
| **TripoSR / SF3D** | GPU (`4.5 GB`) | `1.8 s` / `3.5 s` | **`32.5 s`** | `45.1 s` | `0.605` | `14,485` | Ultra-Fast Fallback |
| **Gemini 3D CAD (Multi-View)** | Cloud API (`0 GB`) | `5.5 s` / `5.5 s` | **`43.6 s`** | `51.1 s` | **`0.753`** | `451` | Prismatic / Occluded Fallback |
| **Sculpted Silhouette** | Local CPU (`0 GB`) | `0.25 s` / `0.25 s` | **`27.9 s`** | `35.4 s` | `0.771`* | `10,349` | Offline CPU Baseline |
| **`duo` Default (`Hunyuan3D + TripoSG`)** | GPU (`8.5 GB` peak) | `32.5 s` / `73.0 s` | **`124.6 s` (~2.1 min)** | `253.6 s` (~4.2 min) | **Best of both** | `≤ 16,000` | **Production Default** |

*\*Sculpted Silhouette receives a `-0.18` ranking penalty in Opsis Studio so deterministic 2.5D reliefs never override true 360° GPU meshes. Re-processing a known video or known catalog objects hits cache in `< 1 s`.*

| 3D Generator | Strengths Observed | Role in Opsis |
| :--- | :--- | :--- |
| **Hunyuan3D-2mini** | Highest geometric fidelity on organic & complex objects (`DualSense 80%`, `Victorinox Knife 86%`, `American Lock 87%`, `Lockwood Cylinder 80%`, `Nintendo Switch 83%`) | **Primary Default (`duo`)** |
| **TripoSG** | Crisp hard-surface geometry & complete mechanical loops (`American Lock` shackle, `keys`, `DualSense 76%`, `Victorinox 73%`) | **Co-Primary / Mutual Fallback (`duo`)** |
| **Gemini 3D CAD** | Cleanest sharp edges for prismatic packaging boxes (`DualSense Box 83%`, `GAN Cube Box 87%`) & occluded objects | **Optional / Prismatic Fallback** |
| **InstantMesh (EasyHOI)** | Verified with official white-bg Zero123++ UNet (`DualSense 73%`, `Victorinox 72%`); older 320px generation yields thinner/less detailed meshes than Hunyuan3D/TripoSG | **Optional (`all_models`)** |
| **TripoSR / SF3D** | Ultra-fast baseline (`< 2s`), noisier surface detail on complex props | **Optional Fallback** |
| **Sculpted Silhouette** | Deterministic CPU relief baseline (penalized `-0.18` in ranking so it never overrides true 360° GPU meshes) | **Offline CPU Fallback** |

### Legacy 36-Mesh Quantitative Audit (`data/models/*.obj`)

Evaluates **36 real GPU-reconstructed 3D object meshes** (`18` **Hunyuan3D-2mini** + `18` **SF3D**) using Opsis's automated 3D quality gate (`audit_reconstructed_object_3d` in `opsis/mesh_qa.py`):

| 3D Generator Backend | Meshes Audited | Auto-QA Certified | Mean QA Score | Mean Metric Dim Accuracy | Mean Triangles |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hunyuan3D-2mini (`*_hunyuan3d.obj`)** | 18 | **16 / 18 (`88.9%`)** | **`0.734`** | **`90.5%`** | `42,580` |
| **SF3D (`*_sf3d.obj`)** | 18 | **16 / 18 (`88.9%`)** | **`0.735`** | **`90.8%`** | `30,901` |
| **Primary Exported Workpiece (`*_workpiece.obj`)** | 18 | **16 / 18 (`88.9%`)** | **`0.735`** | **`90.7%`** | `42,580` |

> [!NOTE]
> **Key Engineering Insights from the Corpus Audit:**
> 1. **Metric Fidelity**: Both Hunyuan3D-2mini and SF3D achieve **`>90%`** dimensional accuracy against verified manufacturer ground-truth specs after Opsis's metric rescaling and arbitration.
> 2. **Mesh Watertightness & Decimation**: Legacy meshes exported prior to `pyfqmr` decimation averaged `30k–42k` triangles with open UV seam edges (`0%` strict watertightness). Upgrading to `pyfqmr` quadric decimation + optional `CoACD` convex hull export (`opsis/object_mesh_3d_gen.py`) provides lightweight, manifold-friendly collision geometry for downstream MuJoCo simulation in Praxis.

---

## 3. Multi-View Orbit Inversion & Pose-Aware 6-Face Texture Baking

Benchmarked on 4 harvested `128 × 128` RGBA object views (`opsis/multiview_geometry.py` + `opsis/object_solver.py`):

| Stage | Backend (CPU Baseline) | Views Processed | Angular Coverage | Latency |
| :--- | :--- | :---: | :---: | :---: |
| **Orbit Pose Inversion** | `opencv_sfm` (SIFT + RANSAC Essential Matrix) | 4 | **`1.000`** | **`149.13 ms`** |
| **Pose-Aware 6-Face UV Bake** | Tri-planar 3×2 UV Atlas (`bake_multiview_texture_onto_obj`) | 6 faces | — | **`42.57 ms`** |

* On CUDA GPUs, `estimate_multiview_orbit_geometry(..., use_gpu=True)` automatically upgrades to **`VGGT-1B`** (or **`MASt3R`**) for feed-forward dense 3D pointmap and camera pose recovery.

---

## 4. EasyHOI / HOLD Contact-Constrained HOI Refinement (`opsis/hoi_contact_refiner.py`)

Benchmarked on a **60-frame bimanual grasp** with synthetic `8–12 mm` fingertip-object penetration into a `60 × 60 × 60 mm` rigid object:

| Metric | Measured Result |
| :--- | :---: |
| **Mean Fingertip Penetration Before** | `10.765 mm` |
| **Mean Fingertip Penetration After** | **`0.090 mm`** |
| **Penetration Reduction** | **`99.2%`** |
| **Refinement Throughput** | **`0.823 ms / frame`** (`~1,215 FPS` on CPU) |

---

## 5. Cross-Cut Visual + Semantic Re-Identification (`opsis/visual_reid.py`)

Evaluated on 6 object tracks spanning 2 cuts of the same parent video (`yt_VID1_shot1`, `yt_VID1_shot2`) plus 1 unrelated parent video (`yt_VID2_shot1`) carrying a generic `scene_object_0` placeholder:

| Metric | Measured Result (CPU `hsv_lab_shape`) |
| :--- | :---: |
| **Cross-Video False Merges** | **`0`** (`100%` parent-video isolation) |
| **Input Shot Tracks → Global Objects** | `6 → 5` (expected `4`; cross-label visual recall improves further with GPU **`DINOv2`**) |
| **Total Re-ID Latency** | **`365.48 ms`** |

---

## 6. Reproducing This Benchmark

```bash
python scripts/benchmark_opsis.py
```

Results are written directly to `docs/benchmarks/opsis_benchmark_results.json`.
