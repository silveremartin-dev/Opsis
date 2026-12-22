# Opsis — Concepts & Technical Roadmap

## 1. Core Concepts

### 1.1 Multi-Cut Videos as Sequences of 0-Cut Shots + Cross-Cut Re-ID
Real-world YouTube videos almost always contain hard camera cuts (unboxings, reviews, tutorials, B-roll).
* **Rule**: A raw video with cuts is NEVER tracked across a cut boundary. `AutomatedVideoSlicer` decomposes any video into an ordered list of **0-cut continuous shots** (with `±0.15 s` boundary trim).
* **Cross-Cut Re-Identification**: Objects are extracted inside each 0-cut shot independently, then matched across shots via **visual color/embedding similarity + VLM semantic family** (`reidentify_objects_across_cuts`). When the same physical object appears in Shot 1 (front view) and Shot 3 (back/side view), its crops are fused into a richer multi-angle 3D reconstruction.

### 1.2 Optional Hands Mode (`has_hands = True | False`)
* **`has_hands = True`** (default for manipulation/unboxing/review videos):
  * Masks out human hands/skin from object crops before 3D generation and texture baking.
  * Tracks object lifecycles (`[frame_appear, frame_disappear]`) including mid-clip entrants (e.g. item emerging from a box).
  * Uses the adult human palm (`~86 mm`) as an invariant **metric scale ruler** to validate or override VLM/web dimensions.
* **`has_hands = False`** (turntables, camera walkarounds, tripod product demos):
  * Skips skin/hand subtraction and hand-presence gates (`min_hand_ratio = 0.0`).
  * Relies on foreground motion/saliency + camera-motion inversion + VLM/web physical grounding.

### 1.3 Metric Scale Grounding (Order-of-Magnitude + Web Verification)
Human perception relies on contextual scale cues (a hand, a table, a known object) to get an **order of magnitude**, then refines exact dimensions from prior knowledge:
1. Measure approximate visual scale from the video (hand ruler when `has_hands = True`, or scene depth / reference objects when `has_hands = False`).
2. Identify the exact product via **Florence-2 + Gemini Vision** and query verified manufacturer dimensions & mass on the web.
3. **Arbitrate**: Keep exact web specs when they agree with the visual order of magnitude (`<= 1.45x`); otherwise enforce the visual metric scale so a `200 mm` box can never be shrunk to a `91 mm` inner item.

### 1.4 Camera-Motion / Object-Rotation Inversion (Multi-Frame Photogrammetry)
Rotating an object in front of a stationary camera is geometrically dual to orbiting a virtual camera around a stationary object. By masking out the background (and hands), multi-frame object crops provide true multi-view parallax — eliminating single-view 3D hallucination.

---

## 2. Roadmap & SOTA Bricks Integration

| Phase | Milestone | SOTA Brick / Module | Status |
| :--- | :--- | :--- | :---: |
| **Phase 1** | Autonomous Opsis repo, 3-pane Studio (`Object Infos`, 3D labels, `Video contains hands` toggle), CLI & Colab notebook | `src/studio/`, `scripts/opsis_cli.py`, `object_solver.py` | **Done** |
| **Phase 2** | Full-clip multi-object discovery, semantic deduplication, VLM dimension preservation & Hand-Ruler Metric Scale Arbitrator | `Florence-2` + `Gemini Vision` + `arbitrate_metric_object_dims` | **Done** |
| **Phase 3** | Lean SOTA 3D Duo (`Hunyuan3D-2mini` + `TripoSG` mutual fallback, selected after 6-model benchmark incl. InstantMesh/TripoSR/Gemini3D/Silhouette) + isotropic scaling + 6-face photographic texture baking | `object_3d_plugins.py`, `bake_multiview_texture_onto_obj` | **Done** |
| **Phase 4** | **Feed-Forward Multi-View Camera-Motion Inversion** (recover relative camera poses & 3D aspect ratios from masked multi-angle crops, feeding pose-aware 6-face baking) | **`VGGT`** (`facebook/VGGT-1B`) / **`MASt3R`** / OpenCV SfM (`opsis/multiview_geometry.py`) | **Done** |
| **Phase 5** | **Cross-Cut Visual Embedding Re-ID** (DINOv2 cosine similarity + HSV/Lab fallback + VLM family + metric scale consistency across all 0-cut shots) | **`DINOv2`** + `reidentify_objects_multimodal` (`opsis/visual_reid.py`) | **Done** |
| **Phase 6** | **Global Relative Metric Scale Graph, Shared Depth Plane & HOI Refinement** (joint log-linear scale solver across co-visible objects + camera-consistent shared metric scene depth plane + EasyHOI/HOLD contact-SDF pose refinement when `has_hands = True`) | `opsis/metric_scale_graph.py` + `opsis/hoi_contact_refiner.py` | **Done** |
| **Phase 7** | **Zero-Friction Praxis Bridge** (installable `opsis` Python package, `opsis/praxis_bridge.py` + `opsis_cli.py export-praxis` object pack & zip bridge for "Opsis produces, Praxis consumes", fast CoACD multi-hull MuJoCo export, and cross-repo Opsis ↔ Praxis contract tests) | `opsis/praxis_bridge.py` + `opsis_cli.py` → `Praxis` | **Done** |
| **Phase 8** | **Cross-Video Canonical 3D Object Library & 3-Branch New-Video Intake** (global reusable object catalog indexed by canonical brand/model + semantic family + metric scale; when Praxis dispatches a video to Opsis, Opsis autonomously handles all 3 cases: **(1)** video already known → return cached assets + `bbox_2d` instantly; **(2)** video unknown, Gemini Vision recognizes already-known objects → retrieve canonical 3D meshes from catalog without GPU regeneration; **(3)** unknown objects → full 3D reconstruction + catalog registration; plus top-right **`📚 Library`** UI modal & `/api/library/lookup` + `.zip` export for Praxis) | `opsis/object_library.py` + Studio `📚 Library` | **Done** |
| **Phase 9** | **Articulated Objects & Movable Sub-Parts (2-Body Pragmatic Scope)** — decompose rigid articulated mechanisms relevant to Praxis (*padlock + shackle*, *box + lid*, *folding knife / hinge*) into 2 rigid sub-part meshes connected by a 1-DoF kinematic joint (`revolute` or `prismatic`) exported as MuJoCo MJCF / URDF | `opsis/articulation_solver.py` *(Planned)* | **Planned** |

---

## 3. Phase 9 Engineering Feasibility & Recommended Tracks

Reconstructing hidden sub-millimeter internal mechanisms (e.g., watch gears) or high-DoF kinematic trees from a static monocular video is not realistic. Opsis therefore scopes **Phase 9** to **3 pragmatic, verifiable engineering tracks**:

1. **Track 9A — 2-Body Differential Motion Segmentation (`SAM-2.1`, Highest Realism)**:
   * When a video shows an object opening or articulating (e.g., *lid lifted off a box*, *padlock shackle sliding/rotating*, *knife blade pivoting*), SAM-2.1 tracks the static base and the moving sub-part as two separate masks.
   * Each sub-part is reconstructed as an independent rigid mesh (`Hunyuan3D-2mini` / `TripoSG`) and coupled via a single fitted 1-DoF joint (`prismatic` for sliding, `revolute` for pivoting) inferred from the observed relative 2D/3D motion.
2. **Track 9B — Gemini Vision Kinematic Priors (Works Even on Static Objects)**:
   * Leveraging Gemini Vision's exact product identification (`padlock`, `hinged box`, `folding knife`, `keyring`), predict the canonical joint type, primary axis, and travel range (mm or degrees), then partition the reconstructed mesh into 2 rigid bodies along the predicted cut plane.
3. **Track 9C — Specialized Open-Source Articulation Models (Exploratory)**:
   * Optional plug-in evaluation of dedicated single-image URDF predictors (`SINGAPO`, `URDF-Anything`, `NAP`) for macro articulated items (boxes, appliances, cabinets), falling back to Track 9A/9B for fine mechanical hardware.

**Recommended Implementation Path**: Combine **Track 9B (Gemini kinematic prior)** with **Track 9A (SAM-2 differential motion when observed)** restricted to the 3 high-value Praxis families (*padlock/shackle*, *box/lid*, *hinged tool/blade*), exporting validated 2-body MJCF/URDF packs directly into the Phase 8 Canonical Object Library.
