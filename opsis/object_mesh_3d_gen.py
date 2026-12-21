"""
Decoupled Single-Image 3D Object Mesh Generator (`src/pose_extraction/object_mesh_3d_gen.py`).

Takes a clean SAM 2-segmented RGB frame + binary object mask + verified metric dimensions
`(width, depth, height)` in mm and reconstructs a true silhouette-faithful, sculpted 3D `.obj`
mesh with UV-mapped `.png` photo texture and `.mtl` material.

Two-tier architecture (100% decoupled from hand pose estimation):
- Tier 1 (Optional GPU Generative 360° 3D): if `hy3dgen` (Hunyuan3D-2mini) is installed on CUDA,
  runs generative single-image-to-3D reconstruction and rescales to exact metric `target_dims_mm`.
- Tier 2 (Fast Sculpted Silhouette Relief Mesh — pure NumPy/OpenCV/Trimesh, ~0.2s):
  Preserves complex concave silhouettes (e.g. PS5 DualSense controller grips, padlock shackles,
  tool handles) via a dense front+back sculpted depth grid stitched cleanly along the exact
  SAM 2 contour boundary, with 1:1 planar UV texture mapping.
"""

import os
from typing import List, Optional

import cv2
import numpy as np
import trimesh


def _save_clean_texture_png(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    out_png_path: str,
) -> tuple:
    """
    Crops the SAM 2 masked object bounding box from `bgr_frame`, fills exterior pixels with
    dilated edge colors (zero background bleed at UV seams), and writes `out_png_path`.
    Returns `(x0, y0, x1, y1)` crop box.
    """
    ys, xs = np.where(obj_mask > 0)
    if len(xs) < 16 or bgr_frame is None or bgr_frame.size == 0:
        cv2.imwrite(out_png_path, np.full((64, 64, 3), 160, dtype=np.uint8))
        return 0, 0, 64, 64

    x0, x1 = max(0, int(xs.min())), min(bgr_frame.shape[1], int(xs.max()) + 1)
    y0, y1 = max(0, int(ys.min())), min(bgr_frame.shape[0], int(ys.max()) + 1)
    crop_bgr = bgr_frame[y0:y1, x0:x1].copy()
    crop_m = (obj_mask[y0:y1, x0:x1] > 0).astype(np.uint8)

    # Edge-color dilation fill outside mask to eliminate seam halos
    if np.any(crop_m > 0) and np.any(crop_m == 0):
        mean_bgr = crop_bgr[crop_m > 0].mean(axis=0).astype(np.uint8)
        dil = cv2.dilate(crop_bgr, np.ones((7, 7), np.uint8), iterations=2)
        crop_bgr[crop_m == 0] = mean_bgr
        border = (cv2.dilate(crop_m, np.ones((9, 9), np.uint8)) > 0) & (crop_m == 0)
        crop_bgr[border] = dil[border]

    ch, cw = crop_bgr.shape[:2]
    max_side = max(ch, cw, 1)
    if max_side > 512:
        sc = 512.0 / max_side
        crop_bgr = cv2.resize(crop_bgr, (max(1, int(cw * sc)), max(1, int(ch * sc))), interpolation=cv2.INTER_AREA)

    cv2.imwrite(out_png_path, crop_bgr)
    return x0, y0, x1, y1


def _decimate_to_target_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    max_faces: int = 20000,
) -> tuple:
    """
    Decimates dense reconstructed meshes to `<= max_faces` triangles for 60 FPS
    Studio rendering and fast MuJoCo collision loading:
      1. Primary: `pyfqmr` Fast Quadric Mesh Reduction (preserves manifold topology & sharp silhouettes)
      2. Fallback: Pure-NumPy spatial voxel-clustering decimation
    """
    if len(faces) <= max_faces:
        return verts, faces
    try:
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))
        simplifier.simplify_mesh(target_count=int(max_faces), aggressiveness=7, preserve_border=True, verbose=0)
        nv, nf, _ = simplifier.getMesh()
        if len(nf) >= 12:
            return np.asarray(nv, dtype=np.float64), np.asarray(nf, dtype=np.int64)
    except Exception:
        pass

    ext = float(np.max(verts.max(0) - verts.min(0)))
    grid_n = max(48.0, min(110.0, float(np.sqrt(max_faces * 0.45))))
    voxel = max(ext / grid_n, 1e-4)
    q_idx = np.floor((verts - verts.min(0)) / voxel).astype(np.int64)
    _, inv, counts = np.unique(q_idx, axis=0, return_inverse=True, return_counts=True)
    new_verts = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(new_verts, inv, verts)
    new_verts /= counts[:, None]
    nf = inv[faces]
    valid = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[valid]
    if len(nf) < 12:
        return verts, faces
    nf_sorted = np.sort(nf, axis=1)
    _, u_idx = np.unique(nf_sorted, axis=0, return_index=True)
    return new_verts, nf[u_idx]


def export_coacd_collision_parts(
    obj_path: str,
    out_obj_path: Optional[str] = None,
    threshold: float = 0.12,
    max_convex_hull: int = 8,
) -> Optional[str]:
    """
    Optional Praxis/MuJoCo bridge brick: decomposes a concave 3D mesh (e.g. padlock
    shackle, mug handle, controller grips) into convex collision hulls using `coacd`
    and exports a combined `*_collision.obj` file. Returns the output path or `None`.
    Uses fast MCTS parameters (`resolution=25`, `mcts_iterations=50`, `max_depth=2`)
    so decomposition finishes in ~2-5s on CPU instead of minutes.
    """
    if not obj_path or not os.path.isfile(obj_path):
        return None
    try:
        import coacd

        mesh = trimesh.load(obj_path, force="mesh")
        if mesh.is_empty or len(mesh.faces) < 4:
            return None
        c_mesh = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
        parts = coacd.run_coacd(
            c_mesh,
            threshold=float(threshold),
            max_convex_hull=int(max_convex_hull),
            preprocess_resolution=25,
            mcts_iterations=50,
            mcts_max_depth=2,
            mcts_nodes=12,
        )
        if not parts:
            return None
        combined = trimesh.util.concatenate([trimesh.Trimesh(vertices=v, faces=f, process=False) for v, f in parts])
        dst = out_obj_path or (os.path.splitext(obj_path)[0] + "_collision.obj")
        combined.export(dst)
        print(f"  [CoACD] Exported {len(parts)} convex collision hulls -> {os.path.basename(dst)}", flush=True)
        return dst
    except Exception:
        return None


def _write_textured_obj(
    verts: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    out_obj_path: str,
    png_name: str,
) -> str:
    if len(faces) > 20000:
        orig_f = len(faces)
        verts, faces = _decimate_to_target_faces(verts, faces, max_faces=16000)
        xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
        ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
        us = np.clip((verts[:, 0] - xmin) / max(xmax - xmin, 1e-3), 0.0, 1.0)
        vs = np.clip((verts[:, 1] - ymin) / max(ymax - ymin, 1e-3), 0.0, 1.0)
        uvs = np.column_stack([us, vs])
        print(f"  [3D-OPT] Auto-decimated mesh {orig_f} -> {len(faces)} triangles (16k detail budget)", flush=True)
    base_no_ext = os.path.splitext(out_obj_path)[0]
    mtl_path = base_no_ext + ".mtl"
    mtl_name = os.path.basename(mtl_path)

    with open(mtl_path, "w", encoding="utf-8") as mf:
        mf.write("newmtl workpiece_tex\n")
        mf.write("Ka 0.25 0.25 0.25\n")
        mf.write("Kd 1.00 1.00 1.00\n")
        mf.write("Ks 0.22 0.22 0.22\n")
        mf.write("Ns 55.0\n")
        mf.write("d 1.0\n")
        mf.write(f"map_Kd {png_name}\n")

    with open(out_obj_path, "w", encoding="utf-8") as of:
        of.write(f"mtllib {mtl_name}\n")
        of.write("o workpiece\n")
        for v in verts:
            of.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for uv in uvs:
            of.write(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
        of.write("usemtl workpiece_tex\n")
        for f in faces:
            a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            of.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return out_obj_path


def _try_existing_cad_catalog(
    object_name: str,
    target_dims_mm: List[float],
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    out_obj_path: str,
) -> Optional[str]:
    """
    Tier 0 (Web/Local CAD Retrieval): checks local verified CAD libraries (YCB / MasterLock)
    matching `object_name` and rescales to exact metric `target_dims_mm` before falling back
    to generative 360° Image-to-3D.
    """
    q = (object_name or "").lower().strip()
    if not q:
        return None
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    models_dir = os.path.join(repo_root, "data", "models")

    # Map known verified local CAD meshes (zero hardcoding per video: keyed strictly by object category)
    cad_candidates = [
        (["master lock", "padlock"], os.path.join(models_dir, "masterlock_body.obj")),
        (["mustard"], os.path.join(models_dir, "ycb", "006_mustard_bottle.obj")),
        (["bleach"], os.path.join(models_dir, "ycb", "021_bleach_cleanser.obj")),
        (["mug"], os.path.join(models_dir, "ycb", "025_mug.obj")),
        (["pitcher"], os.path.join(models_dir, "ycb", "019_pitcher_base.obj")),
        (["sugar"], os.path.join(models_dir, "ycb", "004_sugar_box.obj")),
        (["bowl"], os.path.join(models_dir, "ycb", "024_bowl.obj")),
        (["meat can", "potted meat"], os.path.join(models_dir, "ycb", "010_potted_meat_can.obj")),
    ]
    matched_path = None
    for kws, path in cad_candidates:
        if any(k in q for k in kws) and os.path.isfile(path):
            matched_path = path
            break
    if not matched_path:
        return None

    try:
        mesh = trimesh.load(matched_path, force="mesh")
        mesh.vertices -= mesh.bounding_box.centroid
        ext = np.maximum(mesh.extents, 1e-4)
        w_mm, d_mm, h_mm = float(target_dims_mm[0]), float(target_dims_mm[1]), float(target_dims_mm[2])
        mesh.vertices *= np.array([w_mm / ext[0], h_mm / ext[1], d_mm / ext[2]], dtype=np.float64)[None, :]
        png_path = os.path.splitext(out_obj_path)[0] + ".png"
        _save_clean_texture_png(bgr_frame, obj_mask, png_path)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
        ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
        us = np.clip((verts[:, 0] - xmin) / max(xmax - xmin, 1e-3), 0.0, 1.0)
        vs = np.clip((verts[:, 1] - ymin) / max(ymax - ymin, 1e-3), 0.0, 1.0)
        print(f"  [3D-CAD] Matched verified CAD asset -> {os.path.basename(matched_path)} scaled to {w_mm:.0f}x{d_mm:.0f}x{h_mm:.0f}mm", flush=True)
        return _write_textured_obj(verts, np.column_stack([us, vs]), faces, out_obj_path, os.path.basename(png_path))
    except Exception as e:
        print(f"  [!] CAD asset load skipped ({e})", flush=True)
        return None


_HUNYUAN_FAILED_REASON: Optional[str] = None
_HUNYUAN_PIPE = None


def _try_hunyuan3d_gpu(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> Optional[str]:
    """
    Tier-1 generative 360° Image-to-3D via Hunyuan3D-2mini (`hy3dgen`) on CUDA GPU.
    Caches the loaded pipeline once (or fails fast on subsequent clips to avoid Colab RAM OOM).
    """
    global _HUNYUAN_FAILED_REASON, _HUNYUAN_PIPE
    if _HUNYUAN_FAILED_REASON is not None:
        return None
    try:
        import gc
        import torch
        if not torch.cuda.is_available():
            print("  [3D-GEN] Skipping Hunyuan3D-2mini (no CUDA GPU).", flush=True)
            _HUNYUAN_FAILED_REASON = "no_cuda"
            return None
        from PIL import Image
        try:
            import diffusers.utils as _du
            if not hasattr(_du, "is_flax_available"):
                _du.is_flax_available = lambda: False
        except Exception:
            pass
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        ys, xs = np.where(obj_mask > 0)
        if len(xs) < 100:
            return None
        x0, x1 = max(0, int(xs.min()) - 8), min(bgr_frame.shape[1], int(xs.max()) + 8)
        y0, y1 = max(0, int(ys.min()) - 8), min(bgr_frame.shape[0], int(ys.max()) + 8)
        crop_rgb = cv2.cvtColor(bgr_frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        alpha = ((obj_mask[y0:y1, x0:x1] > 0).astype(np.uint8)) * 255
        rgba = np.dstack([crop_rgb, alpha])
        pil_img = Image.fromarray(rgba, mode="RGBA")

        if _HUNYUAN_PIPE is None:
            print("  [3D-GEN] Loading Hunyuan3D-2mini 360-deg Image-to-3D on CUDA GPU...", flush=True)
            _HUNYUAN_PIPE = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2mini",
                subfolder="hunyuan3d-dit-v2-mini",
                variant="fp16",
            )
        mesh = _HUNYUAN_PIPE(image=pil_img, num_inference_steps=20)[0]
        # Rescale generative mesh to exact verified metric dimensions (mm)
        mesh.vertices -= mesh.bounding_box.centroid
        ext = np.maximum(mesh.extents, 1e-4)
        w_mm, d_mm, h_mm = float(target_dims_mm[0]), float(target_dims_mm[1]), float(target_dims_mm[2])
        scale_vec = np.array([w_mm / ext[0], h_mm / ext[1], d_mm / ext[2]], dtype=np.float64)
        mesh.vertices *= scale_vec[None, :]

        png_path = os.path.splitext(out_obj_path)[0] + ".png"
        _save_clean_texture_png(bgr_frame, obj_mask, png_path)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
        ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
        us = np.clip((verts[:, 0] - xmin) / max(xmax - xmin, 1e-3), 0.0, 1.0)
        vs = np.clip((verts[:, 1] - ymin) / max(ymax - ymin, 1e-3), 0.0, 1.0)
        print(f"  [OK] Hunyuan3D-2mini 360-deg mesh generated ({len(verts)} verts, {len(faces)} faces)!", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return _write_textured_obj(verts, np.column_stack([us, vs]), faces, out_obj_path, os.path.basename(png_path))
    except Exception as e:
        import gc
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()
        _HUNYUAN_FAILED_REASON = str(e)[:200]
        print(f"  [!] Hunyuan3D-2mini unavailable ({_HUNYUAN_FAILED_REASON}), skipping on remaining clips.", flush=True)
        return None


def build_sculpted_textured_obj(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
    grid_res: int = 72,
    use_generative_3d: bool = True,
    object_name: str = "",
) -> str:
    """
    Multi-source 3D object reconstruction cascade:
      - Tier 0: Verified existing 3D CAD mesh retrieval scaled to exact metric dims
      - Tier 1: Generative 360-deg Image-to-3D via Hunyuan3D-2mini on CUDA GPU
      - Tier 2: High-res sculpted concave-silhouette 3D relief with 1:1 UV photo texture
    """
    os.makedirs(os.path.dirname(out_obj_path), exist_ok=True)
    w_mm, d_mm, h_mm = float(target_dims_mm[0]), float(target_dims_mm[1]), float(target_dims_mm[2])

    # Tier 0: Try verified CAD asset match first
    if object_name:
        cad_res = _try_existing_cad_catalog(object_name, target_dims_mm, bgr_frame, obj_mask, out_obj_path)
        if cad_res is not None:
            return cad_res

    # Tier 1: Try generative 360-deg 3D if enabled & installed on CUDA GPU
    if use_generative_3d:
        gen_res = _try_hunyuan3d_gpu(bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        if gen_res is not None:
            return gen_res

    png_path = os.path.splitext(out_obj_path)[0] + ".png"
    x0, y0, x1, y1 = _save_clean_texture_png(bgr_frame, obj_mask, png_path)
    png_name = os.path.basename(png_path)

    ys, xs = np.where(obj_mask > 0)
    if len(xs) < 100:
        m = trimesh.creation.box(extents=[w_mm, h_mm, d_mm])
        verts = np.asarray(m.vertices, dtype=np.float64)
        faces = np.asarray(m.faces, dtype=np.int64)
        us = np.clip((verts[:, 0] / max(w_mm, 1e-3)) + 0.5, 0.0, 1.0)
        vs = np.clip((verts[:, 1] / max(h_mm, 1e-3)) + 0.5, 0.0, 1.0)
        return _write_textured_obj(verts, np.column_stack([us, vs]), faces, out_obj_path, png_name)

    # Clean mask inside crop & compute smooth sculpted thickness profile via distance transform
    crop_m = (obj_mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    crop_m = cv2.morphologyEx(crop_m, cv2.MORPH_CLOSE, kernel)

    gh = grid_res
    gw = max(24, int(round(grid_res * (crop_m.shape[1] / max(crop_m.shape[0], 1)))))
    gw = min(gw, int(grid_res * 1.6))

    m_grid = (cv2.resize(crop_m, (gw, gh), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    # Compute smooth rounded 3D pillow/sculpted thickness (zero flat-box corners, preserves concave cutouts!)
    dt = cv2.distanceTransform(m_grid, cv2.DIST_L2, 5).astype(np.float64)
    dt_max = max(float(dt.max()), 1.0)
    # Ellipsoidal cross-section: sqrt(1 - (1 - t)^2) gives smooth, realistic rounded 3D volume
    t_norm = np.clip(dt / dt_max, 0.0, 1.0)
    relief = np.sqrt(np.clip(1.0 - (1.0 - t_norm) ** 2, 0.0, 1.0))
    relief = cv2.GaussianBlur(relief.astype(np.float32), (5, 5), 0).astype(np.float64)
    z_half = (0.18 + 0.82 * relief) * (0.5 * d_mm)

    # Build front (+Z) and back (-Z) vertex grids ONLY for occupied mask pixels
    front_idx = np.full((gh, gw), -1, dtype=np.int64)
    back_idx = np.full((gh, gw), -1, dtype=np.int64)
    verts = []
    uvs = []

    span_x = max(gw - 1, 1)
    span_y = max(gh - 1, 1)
    for r in range(gh):
        for c in range(gw):
            if m_grid[r, c] > 0:
                u = c / float(span_x)
                v = 1.0 - (r / float(span_y))
                px = (u - 0.5) * w_mm
                py = (v - 0.5) * h_mm
                pz = float(z_half[r, c])

                front_idx[r, c] = len(verts)
                verts.append([px, py, pz])
                uvs.append([u, v])

                back_idx[r, c] = len(verts)
                verts.append([px, py, -pz])
                uvs.append([u, v])

    faces = []
    # Triangulate front and back sculpted surfaces (preserves exact concave shape!)
    for r in range(gh - 1):
        for c in range(gw - 1):
            f00, f01, f10, f11 = front_idx[r, c], front_idx[r, c + 1], front_idx[r + 1, c], front_idx[r + 1, c + 1]
            b00, b01, b10, b11 = back_idx[r, c], back_idx[r, c + 1], back_idx[r + 1, c], back_idx[r + 1, c + 1]
            if f00 >= 0 and f01 >= 0 and f10 >= 0 and f11 >= 0:
                faces.append([f00, f10, f11])
                faces.append([f00, f11, f01])
                faces.append([b00, b11, b10])
                faces.append([b00, b01, b11])
            elif f00 >= 0 and f01 >= 0 and f10 >= 0:
                faces.append([f00, f10, f01])
                faces.append([b00, b01, b10])
            elif f01 >= 0 and f10 >= 0 and f11 >= 0:
                faces.append([f01, f10, f11])
                faces.append([b01, b11, b10])
            elif f00 >= 0 and f01 >= 0 and f11 >= 0:
                faces.append([f00, f11, f01])
                faces.append([b00, b01, b11])
            elif f00 >= 0 and f10 >= 0 and f11 >= 0:
                faces.append([f00, f10, f11])
                faces.append([b00, b11, b10])

    # Stitch watertight side walls along every silhouette boundary edge
    for r in range(gh):
        for c in range(gw):
            if front_idx[r, c] < 0:
                continue
            # Check right neighbor (r, c+1) and bottom neighbor (r+1, c) for boundary stitches
            for dr, dc in ((0, 1), (1, 0)):
                r2, c2 = r + dr, c + dc
                if 0 <= r2 < gh and 0 <= c2 < gw and front_idx[r2, c2] >= 0:
                    # If either perpendicular side is empty, this edge lies on the silhouette boundary
                    if dr == 0:
                        is_edge = (r == 0 or front_idx[r - 1, c] < 0 or front_idx[r - 1, c2] < 0) or (
                            r == gh - 1 or front_idx[r + 1, c] < 0 or front_idx[r + 1, c2] < 0
                        )
                    else:
                        is_edge = (c == 0 or front_idx[r, c - 1] < 0 or front_idx[r2, c - 1] < 0) or (
                            c == gw - 1 or front_idx[r, c + 1] < 0 or front_idx[r2, c + 1] < 0
                        )
                    if is_edge:
                        fa, fb = front_idx[r, c], front_idx[r2, c2]
                        ba, bb = back_idx[r, c], back_idx[r2, c2]
                        faces.append([fa, fb, bb])
                        faces.append([fa, bb, ba])

    verts_arr = np.asarray(verts, dtype=np.float64)
    uvs_arr = np.asarray(uvs, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    return _write_textured_obj(verts_arr, uvs_arr, faces_arr, out_obj_path, png_name)
