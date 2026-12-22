# Sources, Provenance & External Materials

This document provides attribution, provenance records, and licensing references for all external video streams, foundation models, and open-source software libraries integrated into **Opsis**.

---

## 1. Curated YouTube Video Corpus (`data/youtube_curated_sources.json`)

All video streams ingested into Opsis are public tabletop object showcase, unboxing, teardown, or manipulation demonstrations on YouTube. They remain the intellectual property of their original creators; Opsis extracts purely 3D object geometry, photographic textures, camera optics, and physical metadata under research and engineering use.

| Source ID | Channel / Category | YouTube URL | Primary Object | Verified Metric Dims (mm) | Mass (g) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `lpl_dropkey_cylinder` | LockPickingLawyer | [youtu.be/RRunwAI7N5Q](https://www.youtube.com/watch?v=RRunwAI7N5Q) | Drop Key Rim Cylinder | `35 × 35 × 42` | `47 g` |
| `lpl_masterlock_no3` | LockPickingLawyer | [youtu.be/uOO8yA2eU7M](https://www.youtube.com/watch?v=uOO8yA2eU7M) | Master Lock No. 3 Padlock | `40 × 22 × 50` | `195 g` |
| `lpl_abus_80ti40` | LockPickingLawyer | [youtu.be/ayh9W1xz8EE](https://www.youtube.com/watch?v=ayh9W1xz8EE) | Abus 80TI/40 Titalium Padlock | `40 × 20 × 48` | `175 g` |
| `lpl_american_lock_1100` | LockPickingLawyer | [youtu.be/StZCIDBKI-A](https://www.youtube.com/watch?v=StZCIDBKI-A) | American Lock 1100 Padlock | `44 × 19 × 45` | `140 g` |
| `ifixit_dualsense_teardown` | iFixit | [youtu.be/6K_jcXrtrx8](https://www.youtube.com/watch?v=6K_jcXrtrx8) | PS5 DualSense Controller | `160 × 66 × 106` | `280 g` |
| `diy_rigid_containers` | Creative DIY | [youtu.be/mA3QtWz7RMQ](https://www.youtube.com/watch?v=mA3QtWz7RMQ) | WD-40 Spray Can & Rigid Container | `66 × 66 × 200` | `380 g` |
| `pov_gan_rubiks_cube` | SpeedCube POV | [youtu.be/abSP6_MrS-M](https://www.youtube.com/watch?v=abSP6_MrS-M) | GAN 3×3 Speedcube | `56 × 56 × 56` | `74 g` |
| `ifixit_joycon_teardown` | Electronics Repair | [youtu.be/fTK4INVleko](https://www.youtube.com/watch?v=fTK4INVleko) | Nintendo Switch Joy-Con | `36 × 14 × 102` | `49 g` |
| `asmr_mechanical_keyboard` | Custom Keyboards | [youtu.be/oMihSMgndEQ](https://www.youtube.com/watch?v=oMihSMgndEQ) | Custom 75% Mechanical Keyboard | `315 × 140 × 32` | `980 g` |
| `victorinox_swiss_army_knife` | EDC Tabletop | [youtu.be/KMZAdG07tCQ](https://www.youtube.com/watch?v=KMZAdG07tCQ) | Victorinox Swiss Army Knife | `91 × 26 × 18` | `82 g` |
| `bodum_pour_over_carafe` | Coffee Tabletop | [youtu.be/uIwm_mJ6HU8](https://www.youtube.com/watch?v=uIwm_mJ6HU8) | Bodum Pour-Over Glass Carafe | `120 × 120 × 215` | `410 g` |

---

## 2. Integrated Foundation Models & Research Bricks

Opsis follows a pragmatic integration philosophy, combining open-source state-of-the-art foundation models into a unified Video-to-3D-Object pipeline:

| Component | Source Project / Institution | License / Terms | Role in Opsis |
| :--- | :--- | :--- | :--- |
| **Hunyuan3D-2mv & 2mini** | Tencent (`Tencent/Hunyuan3D-2`) | Tencent Open License | Primary default 360° generative 3D object mesh reconstruction (`duo` mode). |
| **TripoSG** | VAST AI Research (`VAST-AI-Research/TripoSG`) | MIT | Co-primary / mutual fallback rectified-flow 360° Image-to-3D generator (`duo` mode). |
| **InstantMesh (Zero123++ + LRM)** | Tencent ARC (`TencentARC/InstantMesh`) | Apache 2.0 | Optional single-frame 3D plugin (white-background Zero123++ UNet + FlexiCubes LRM, used in EasyHOI). |
| **SF3D / TripoSR** | Stability AI (`stable-fast-3d` / `TripoSR`) | Stability Community / MIT | Optional fast Level-2 fallback 360° Image-to-3D mesh generator. |
| **TRELLIS** | Microsoft Research (`microsoft/TRELLIS`) | MIT | Optional Level-2 structured-latent multi-view 3D generation plugin (mesh-only mode). |
| **VGGT-1B** | Meta AI & University of Oxford (`facebookresearch/vggt`, CVPR 2025) | VGGT License | Feed-forward multi-view camera pose & dense 3D pointmap inversion from harvested object crops. |
| **MASt3R** | Naver Labs Europe (`naver/mast3r`) | CC-BY-NC-SA 4.0 | Secondary pairwise dense 3D pointmap matching fallback. |
| **DINOv2 (`dinov2-small`)** | Meta AI (`facebook/dinov2-small`) | Apache 2.0 | Self-supervised visual embeddings for cross-cut physical object re-identification. |
| **Depth-Pro** | Apple (`apple/DepthPro-hf`) | Apple Sample Code License | Zero-shot metric monocular depth and focal length estimation per co-visible object. |
| **Florence-2** | Microsoft (`microsoft/Florence-2-base`) | MIT | Zero-shot periodic multi-object `<OD>` detection across full video clips. |
| **SAM 2 (`ultralytics`)** | Meta AI / Ultralytics | Apache 2.0 / AGPL-3.0 | Prompted video object segmentation and mask propagation with negative hand prompts. |
| **GroundingDINO** | IDEA Research (`IDEA-Research/grounding-dino-tiny`) | Apache 2.0 | Open-vocabulary text-to-box object localization on keyframes. |
| **BiRefNet / RMBG-2.0** | ZhengPeng7 / BRIA AI | MIT / Non-commercial | High-resolution foreground alpha matting for crisp metallic and thin object cutouts. |
| **FoundationPose** | NVIDIA (`NVlabs/FoundationPose`, CVPR 2024) | NVIDIA Source Code License | Optional GPU 6-DoF rigid object pose registration and tracking. |
| **EasyHOI / HOLD Priors** | Liu et al. (CVPR 2025) / Fan et al. (CVPR 2024) | Research / Inspired | Contact-attraction + SDF non-penetration formulation for `opsis/hoi_contact_refiner.py`. |
| **Gemini Vision & Web Grounding** | Google DeepMind / Wikipedia | Commercial API / CC-BY-SA | Multi-view 2×2 contact sheet product identification and real-world manufacturer physical specs. |

---

## 3. Core Open-Source Libraries

* **`PyTorch` & `torchvision`**: Neural network inference and CUDA GPU acceleration (BSD-3-Clause).
* **`transformers` & `diffusers`**: Hugging Face model loading for Florence-2, Depth-Pro, DINOv2, BiRefNet, and 3D pipelines (Apache 2.0).
* **`OpenCV` (`opencv-python`)**: Video I/O, SIFT/ORB Essential Matrix SfM, `solvePnPRansac`, and image processing (Apache 2.0).
* **`trimesh` & `scipy`**: 3D mesh I/O, triangle silhouette QA, Savitzky-Golay smoothing, and SE(3) rotations (MIT / BSD-3-Clause).
* **`pyfqmr`**: Fast Quadric Mesh Reduction for manifold-preserving 3D decimation (MIT).
* **`CoACD`**: Approximate convex decomposition for concave MuJoCo collision meshes exported to Praxis (MIT).
* **`MediaPipe`**: Semantic 2D hand landmark detection for hand-exclusion masking (Apache 2.0).
* **`FastAPI` & `Three.js`**: Opsis Studio backend API and 3-pane interactive WebGL 3D inspector (MIT).
* **`yt-dlp` & `ffmpeg`**: Video ingestion and 0-cut media slicing (Unlicense / LGPL).

---

## 4. Software License

The **Opsis** codebase, tools, and algorithms are released under the **MIT License**. See [`LICENSE`](../LICENSE) for complete terms.
