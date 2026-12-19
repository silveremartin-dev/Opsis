"""
Visual 2D-to-3D Object Mask Tracker & Depth-Based 3D Mesh Reconstructor
(`src/pose_extraction/sam2_object_reconstructor.py`).

Replaces blind grasp-midpoint object proxies on uncalibrated YouTube videos with:
1. Automated grasp-point prompting -> `SAM2VideoPredictor` (`ultralytics`, `sam2.1_b.pt`)
   to track the REAL pixel mask of the manipulated object across every video frame
   (even when hands release or temporarily occlude it).
2. True 2D-to-3D object pose lifting: extracts per-frame mask centroid `(u, v)`, principal
   axis orientation (`minAreaRect`), and lifts to metric 3D camera coordinates `(X, Y, Z)`
   using the observed hand depth plane + Savitzky-Golay smoothing.
3. Pure-PyTorch 3D `.obj` mesh reconstruction via `Depth-Anything-V2` (`transformers`)
   applied to the SAM 2-segmented object keyframe (zero C++ `torchmcubes` build failures),
   producing a centered, watertight metric `.obj` mesh matching the real object silhouette.
"""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot
import trimesh

from src.pose_extraction.youtube_object_tracker import project_obb_to_norm_2d


def find_initial_grasp_prompt(
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    img_w: int,
    img_h: int,
) -> Tuple[int, Tuple[int, int]]:
    """
    Finds the best keyframe and 2D pixel coordinate `(px, py)` lying on the manipulated object
    (midpoint between RH and LH grasp pockets when both hands are visible, or thumb-index pinch).
    """
    n = max(len(rh_2d), len(lh_2d))
    best_frame = 0
    best_pt = (img_w // 2, img_h // 2)

    def _valid2d(pts):
        return pts and len(pts) == 21 and pts[0][0] >= 0.0 and pts[0][1] >= 0.0

    for i in range(n):
        r = rh_2d[i] if i < len(rh_2d) and _valid2d(rh_2d[i]) else None
        l = lh_2d[i] if i < len(lh_2d) and _valid2d(lh_2d[i]) else None
        if r is not None and l is not None:
            rx = 0.5 * (r[4][0] + r[8][0])
            ry = 0.5 * (r[4][1] + r[8][1])
            lx = 0.5 * (l[4][0] + l[8][0])
            ly = 0.5 * (l[4][1] + l[8][1])
            return i, (int(round(0.5 * (rx + lx) * img_w)), int(round(0.5 * (ry + ly) * img_h)))
        if r is not None and best_frame == 0:
            best_frame = i
            best_pt = (
                int(round(0.5 * (r[4][0] + r[8][0]) * img_w)),
                int(round(0.5 * (r[4][1] + r[8][1]) * img_h)),
            )
    return best_frame, best_pt


def _skin_fraction_in_mask(bgr_frame: np.ndarray, mask_bin: np.ndarray) -> float:
    """Returns fraction of pixels inside `mask_bin` that match human skin (YCrCb + HSV)."""
    if bgr_frame is None or mask_bin is None:
        return 0.0
    m = mask_bin > 0
    area = int(np.count_nonzero(m))
    if area < 20:
        return 0.0
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)
    skin_y = cv2.inRange(ycrcb, np.array([40, 135, 82]), np.array([255, 178, 128]))
    skin_h = cv2.inRange(hsv, np.array([0, 22, 42]), np.array([24, 220, 255]))
    skin = (skin_y > 0) & (skin_h > 0)
    return float(np.count_nonzero(skin & m)) / float(area)


def _box_near_active_hands(
    box: List[int],
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    img_w: int,
    img_h: int,
    max_dist_px: float = 140.0,
) -> bool:
    """
    Physical manipulation criterion: an object is only considered manipulated if at least one
    active hand approaches/contacts its bounding box during the clip (rejects static untouched
    background clutter sitting in corners).
    """
    x0, y0, x1, y1 = [float(v) for v in box]
    n = max(len(rh_2d), len(lh_2d))
    step = max(1, n // 40)
    hits = 0
    for i in range(0, n, step):
        for track in (rh_2d, lh_2d):
            if i >= len(track):
                continue
            pts = track[i]
            if not (pts and len(pts) == 21 and pts[0][0] > -0.95):
                continue
            for k in (4, 8, 9, 12):  # thumb tip, index tip, palm, middle tip
                px = float(pts[k][0]) * img_w
                py = float(pts[k][1]) * img_h
                dx = max(0.0, x0 - px, px - x1)
                dy = max(0.0, y0 - py, py - y1)
                if np.hypot(dx, dy) <= max_dist_px:
                    hits += 1
                    break
            if hits >= 2:
                return True
    return False


def collect_negative_hand_points(
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    frame_idx: int,
    img_w: int,
    img_h: int,
    pos_pt: Tuple[int, int],
) -> List[List[int]]:
    """
    Collects dense 2D negative prompt points (`label = 0`) across wrists, palms, knuckles,
    and forearm entry stubs so SAM 2 strictly excludes human skin/arms and segments ONLY
    the rigid object held between the fingers.
    """
    neg_pts: List[List[int]] = []
    px, py = pos_pt
    for track in (rh_2d, lh_2d):
        if frame_idx < len(track):
            pts = track[frame_idx]
            if pts and len(pts) == 21 and pts[0][0] > -0.95 and pts[9][0] > -0.95:
                # Wrist, thumb MCP, index/middle/ring/pinky MCPs
                cand_coords = [(float(pts[j][0]) * img_w, float(pts[j][1]) * img_h) for j in (0, 2, 5, 9, 13, 17)]
                # Add forearm stub point behind wrist along (wrist - middle_mcp)
                w_x, w_y = float(pts[0][0]) * img_w, float(pts[0][1]) * img_h
                m_x, m_y = float(pts[9][0]) * img_w, float(pts[9][1]) * img_h
                cand_coords.append((w_x + 0.55 * (w_x - m_x), w_y + 0.55 * (w_y - m_y)))
                for fx_p, fy_p in cand_coords:
                    nx, ny = int(round(fx_p)), int(round(fy_p))
                    if 0 <= nx < img_w and 0 <= ny < img_h:
                        if (nx - px) ** 2 + (ny - py) ** 2 > 18 * 18:
                            neg_pts.append([nx, ny])
    return neg_pts


def detect_secondary_tool_prompt(
    rh_3d: List[List[List[float]]],
    lh_3d: List[List[List[float]]],
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    img_w: int,
    img_h: int,
    min_hand_separation_mm: float = 120.0,
) -> Optional[Tuple[int, Tuple[int, int]]]:
    """
    Automatically detects whether a second independent object/tool is being grasped by the
    dominant hand (RH) while the non-dominant hand (LH) holds the primary workpiece.
    Triggered when both hands are clearly separated (`> 120 mm` between grasp pockets)
    and RH thumb-index aperture indicates an active pinch (`< 45 mm`).
    """
    n = min(len(rh_3d), len(lh_3d), len(rh_2d), len(lh_2d))
    for i in range(n):
        r3, l3 = rh_3d[i], lh_3d[i]
        r2, l2 = rh_2d[i], lh_2d[i]
        if not (r3 and l3 and r2 and l2 and len(r3) == 21 and len(l3) == 21):
            continue
        if r2[0][0] < 0.0 or l2[0][0] < 0.0:
            continue
        r_arr = np.asarray(r3, dtype=np.float64)
        l_arr = np.asarray(l3, dtype=np.float64)
        if not (np.any(np.abs(r_arr) > 1e-3) and np.any(np.abs(l_arr) > 1e-3)):
            continue
        r_pinch = 0.5 * (r_arr[4] + r_arr[8])
        l_pinch = 0.5 * (l_arr[4] + l_arr[8])
        sep_mm = float(np.linalg.norm(r_pinch - l_pinch))
        rh_aperture = float(np.linalg.norm(r_arr[4] - r_arr[8]))
        if sep_mm > min_hand_separation_mm and 4.0 < rh_aperture < 45.0:
            tx = int(round(0.5 * (r2[4][0] + r2[8][0]) * img_w))
            ty = int(round(0.5 * (r2[4][1] + r2[8][1]) * img_h))
            return i, (tx, ty)
    return None


def _export_textured_obj(
    mesh: "trimesh.Trimesh",
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    out_obj_path: str,
) -> str:
    """
    Exports a Wavefront `.obj` mesh with planar UV coordinates (`vt`), companion `.mtl`
    material, and cropped RGB `.png` texture extracted directly from the SAM 2 video frame.
    """
    base_no_ext = os.path.splitext(out_obj_path)[0]
    png_path = base_no_ext + ".png"
    mtl_path = base_no_ext + ".mtl"
    mtl_name = os.path.basename(mtl_path)
    png_name = os.path.basename(png_path)

    # 1. Crop & save clean masked RGB texture PNG (fill background with mean object color to prevent edge bleed)
    ys, xs = np.where(obj_mask > 0)
    if len(xs) >= 16 and bgr_frame is not None and bgr_frame.size > 0:
        x0, x1 = max(0, int(xs.min())), min(bgr_frame.shape[1], int(xs.max()) + 1)
        y0, y1 = max(0, int(ys.min())), min(bgr_frame.shape[0], int(ys.max()) + 1)
        crop_bgr = bgr_frame[y0:y1, x0:x1].copy()
        crop_m = obj_mask[y0:y1, x0:x1] > 0
        if np.any(crop_m):
            mean_bgr = crop_bgr[crop_m].mean(axis=0).astype(np.uint8)
            crop_bgr[~crop_m] = mean_bgr
        # Resize texture cleanly to <= 512px max side for fast Three.js loading
        ch, cw = crop_bgr.shape[:2]
        max_side = max(ch, cw, 1)
        if max_side > 512:
            scale = 512.0 / max_side
            crop_bgr = cv2.resize(crop_bgr, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(png_path, crop_bgr)
    else:
        cv2.imwrite(png_path, np.full((64, 64, 3), 160, dtype=np.uint8))

    # 2. Write companion .mtl file referencing the PNG texture
    with open(mtl_path, "w", encoding="utf-8") as mf:
        mf.write("newmtl workpiece_tex\n")
        mf.write("Ka 0.25 0.25 0.25\n")
        mf.write("Kd 1.00 1.00 1.00\n")
        mf.write("Ks 0.20 0.20 0.20\n")
        mf.write("Ns 60.0\n")
        mf.write("d 1.0\n")
        mf.write(f"map_Kd {png_name}\n")

    # 3. Compute planar UV coordinates (u, v) in [0, 1] from vertex (X, Y) bounds
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
    ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    dx = max(xmax - xmin, 1e-3)
    dy = max(ymax - ymin, 1e-3)
    us = np.clip((verts[:, 0] - xmin) / dx, 0.0, 1.0)
    vs = np.clip((verts[:, 1] - ymin) / dy, 0.0, 1.0)

    with open(out_obj_path, "w", encoding="utf-8") as of:
        of.write(f"mtllib {mtl_name}\n")
        of.write("o workpiece\n")
        for v in verts:
            of.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for u, v in zip(us, vs):
            of.write(f"vt {u:.5f} {v:.5f}\n")
        of.write("usemtl workpiece_tex\n")
        for f in faces:
            a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            of.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")

    return out_obj_path


def build_metric_obj_from_mask_and_depth(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
    device: str = "cuda",
    object_name: str = "",
) -> str:
    """
    Reconstructs a clean, watertight, chamfered metric 3D CAD `.obj` mesh + photo-projected
    RGB `.png`/`.mtl` texture from a SAM 2 object silhouette mask and real physical dimensions
    `(width, depth, height)` in mm.

    Avoids noisy monocular depth "pebble" artifacts by fitting a smooth beveled extrusion
    (or beveled cylinder for circular silhouettes) directly to the cleaned SAM 2 contour.
    """
    os.makedirs(os.path.dirname(out_obj_path), exist_ok=True)
    w_mm, d_mm, h_mm = float(target_dims_mm[0]), float(target_dims_mm[1]), float(target_dims_mm[2])
    ys, xs = np.where(obj_mask > 0)
    if len(xs) < 100:
        m = trimesh.creation.box(extents=[w_mm, h_mm, d_mm])
        return _export_textured_obj(m, bgr_frame, obj_mask, out_obj_path)

    # Delegate to the decoupled sculpted/generative 3D object mesh generator
    from opsis.object_mesh_3d_gen import build_sculpted_textured_obj

    return build_sculpted_textured_obj(
        bgr_frame=bgr_frame,
        obj_mask=obj_mask,
        target_dims_mm=target_dims_mm,
        out_obj_path=out_obj_path,
        grid_res=72,
        use_generative_3d=(device == "cuda"),
        object_name=object_name,
    )


def track_and_reconstruct_object_sam2(
    video_path: str,
    rh_3d: List[List[List[float]]],
    lh_3d: List[List[List[float]]],
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    dims_mm: List[float],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    out_obj_path: str,
    origin_cam_mm: Optional[np.ndarray] = None,
    device: str = "cuda",
    object_name: str = "",
    object_3d_plugin: str = "auto",
    object_6dof_plugin: str = "auto",
) -> Tuple[List[Dict], str]:
    """
    Runs `SAM2VideoPredictor` (`sam2.1_b.pt`) on GPU to track the real manipulated object mask
    across every video frame, lifts the real 2D mask centroid + orientation into 6-DoF 3D poses,
    and reconstructs a real silhouette-matched metric `.obj` mesh.
    """
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max(len(rh_3d), len(lh_3d))
    cap.release()

    origin = np.array([0.0, 0.0, 750.0], dtype=np.float64) if origin_cam_mm is None else np.asarray(origin_cam_mm, dtype=np.float64)
    M_CV2GL = np.diag([1.0, -1.0, -1.0])
    half_extents = np.maximum(np.asarray(dims_mm, dtype=np.float64) * 0.5, 5.0)

    # Grounded-SAM-2: prefer text-prompted GroundingDINO object box ONLY IF it is actually
    # approached/manipulated by an active hand (rejects static untouched corner clutter!).
    gd_box = None
    if object_name and object_name != "Manipulated Object":
        from opsis.grounded_sam2_detector import detect_object_box_grounding_dino
        gd_res = detect_object_box_grounding_dino(video_path, object_name, device=device)
        if gd_res is not None:
            cand_f, cand_box, _ = gd_res
            if _box_near_active_hands(cand_box, rh_2d, lh_2d, w, h, max_dist_px=140.0):
                prompt_f, gd_box = cand_f, cand_box
                px = (gd_box[0] + gd_box[2]) // 2
                py = (gd_box[1] + gd_box[3]) // 2
            else:
                print(
                    f"  [SAM2] Rejected static background GroundingDINO box {cand_box} (untouched by hands); "
                    f"using active grasp-pocket contact prompt.",
                    flush=True,
                )

    if gd_box is None:
        prompt_f, (px, py) = find_initial_grasp_prompt(rh_2d, lh_2d, w, h)
    neg_pts = collect_negative_hand_points(rh_2d, lh_2d, prompt_f, w, h, (px, py))
    pts_prompt = [[px, py]] + neg_pts
    lbl_prompt = [1] + [0] * len(neg_pts)
    print(
        f"  [SAM2] Prompting object mask at frame {prompt_f}, pos=({px}, {py}), "
        f"grounded_box={gd_box is not None}, neg_hand_pts={len(neg_pts)}...",
        flush=True,
    )

    from ultralytics.models.sam import SAM2VideoPredictor

    # OpenCV 4.14 compatibility guard: Ultralytics SAM2 may pass bool masks to cv2.resize
    _orig_cv2_resize = cv2.resize

    def _safe_cv2_resize(src, dsize, *args, **kwargs):
        if isinstance(src, np.ndarray) and src.dtype == np.bool_:
            src = src.astype(np.uint8)
        return _orig_cv2_resize(src, dsize, *args, **kwargs)

    cv2.resize = _safe_cv2_resize
    try:
        overrides = {
            "conf": 0.25,
            "task": "segment",
            "mode": "predict",
            "imgsz": 640,
            "model": "sam2.1_b.pt",
            "save": False,
            "verbose": False,
        }
        predictor = SAM2VideoPredictor(overrides=overrides)
        if gd_box is not None:
            results = predictor(source=video_path, bboxes=[gd_box], stream=True)
        else:
            results = predictor(source=video_path, points=pts_prompt, labels=lbl_prompt, stream=True)

        centroids_2d: List[Optional[Tuple[float, float]]] = []
        angles_rad: List[float] = []
        all_masks: List[Optional[np.ndarray]] = []
        best_mask = None
        best_bgr = None
        best_area = 0

        for f_i, res in enumerate(results):
            mask_bin = None
            if res.masks is not None and res.masks.data is not None and len(res.masks.data) > 0:
                m_arr = res.masks.data[0].cpu().numpy().astype(np.float32)
                mask_bin = (cv2.resize(m_arr, (w, h)) > 0.5).astype(np.uint8)
                area = int(mask_bin.sum())
                if area > 150:
                    ys, xs = np.where(mask_bin > 0)
                    cu, cv_y = float(xs.mean()), float(ys.mean())
                    pts_cnt = np.column_stack([xs, ys]).astype(np.float32)
                    (_, _), (_, _), ang_deg = cv2.minAreaRect(pts_cnt)
                    centroids_2d.append((cu, cv_y))
                    angles_rad.append(float(np.deg2rad(ang_deg)))
                    all_masks.append(mask_bin)
                    if res.orig_img is not None:
                        # Strongly prefer UNGRASPED, finger-free, non-skin object frames for 3D mesh
                        # reconstruction (much cleaner geometry & photo texture than occluded grasps!)
                        skin_frac = _skin_fraction_in_mask(res.orig_img, mask_bin)
                        tips_on_mask = 0
                        for _trk in (rh_2d, lh_2d):
                            if f_i < len(_trk):
                                _pts = _trk[f_i]
                                if _pts and len(_pts) == 21 and _pts[0][0] > -0.95:
                                    for _tk in (4, 8, 12, 16, 20):
                                        _tx = int(round(float(_pts[_tk][0]) * w))
                                        _ty = int(round(float(_pts[_tk][1]) * h))
                                        if 0 <= _tx < w and 0 <= _ty < h and mask_bin[_ty, _tx] > 0:
                                            tips_on_mask += 1
                        ungrasped_bonus = 2.0 if tips_on_mask == 0 else (1.1 if tips_on_mask <= 1 else 0.55)
                        eff_area = area * ungrasped_bonus * (0.05 if skin_frac > 0.45 else (1.0 - 0.8 * skin_frac))
                        if eff_area > best_area:
                            best_area = eff_area
                            best_mask = mask_bin.copy()
                            best_bgr = res.orig_img.copy()
                    continue
            centroids_2d.append(None)
            angles_rad.append(0.0)
            all_masks.append(None)
    finally:
        cv2.resize = _orig_cv2_resize

    # Clean 2-Level 3D Object Reconstruction: Level 1 (CAD) -> Level 2 (Hunyuan3D / TRELLIS / TripoSG)
    if best_mask is not None and best_bgr is not None:
        from opsis.object_3d_plugins import reconstruct_object_3d_with_plugins
        res_path, backend = reconstruct_object_3d_with_plugins(
            best_bgr,
            best_mask,
            dims_mm,
            out_obj_path,
            object_name=object_name,
            plugin_mode=object_3d_plugin,
        )
        if res_path is not None:
            print(f"  [3D-OBJ] Reconstructed via {backend} -> {out_obj_path} (mask area={best_area} px)", flush=True)
        else:
            print(f"  [!] Level 1/2 3D object plugins unavailable for '{object_name}', using sculpted fallback.", flush=True)
            build_metric_obj_from_mask_and_depth(
                best_bgr, best_mask, dims_mm, out_obj_path, device="cpu", object_name=""
            )
    else:
        trimesh.creation.box(extents=dims_mm).export(out_obj_path)

    # Compute reference depth Z_cam (mm) from active hand wrists
    z_samples = []
    for f_i in range(min(len(rh_3d), len(lh_3d))):
        for hand in (rh_3d[f_i], lh_3d[f_i]):
            if hand and len(hand) == 21 and any(abs(v) > 1e-3 for v in hand[0]):
                cam_p = (np.asarray(hand[0], dtype=np.float64) @ M_CV2GL.T) + origin
                z_samples.append(float(cam_p[2]))
    z_ref = float(np.median(z_samples)) if z_samples else float(origin[2])

    # True 3-axis Rigid 6-DoF SE(3) Object Tracking Plugin (FoundationPose -> BundleSDF -> PnP SE(3))
    try:
        from opsis.object_6dof_tracker import solve_object_6dof_with_plugins
        poses_6dof, dof_backend = solve_object_6dof_with_plugins(
            video_path, out_obj_path, all_masks, fx, fy, cx, cy, z_ref, plugin_mode=object_6dof_plugin
        )
        if poses_6dof and len(poses_6dof) >= 10:
            wp_out_6dof: List[Dict] = []
            for i in range(max(len(poses_6dof), n_frames)):
                t_cam, R_cam = poses_6dof[min(i, len(poses_6dof) - 1)]
                pos_three = (t_cam - origin) @ M_CV2GL.T
                R_three = M_CV2GL @ R_cam @ M_CV2GL.T
                q = Rot.from_matrix(R_three).as_quat()
                wp_2d, bbox_2d = project_obb_to_norm_2d(pos_three, R_three, half_extents, origin, fx, fy, cx, cy, w, h)
                wp_out_6dof.append({
                    "workpiece_pos": [round(float(v), 2) for v in pos_three],
                    "workpiece_quat": [round(float(v), 5) for v in q],
                    "wp_2d": wp_2d,
                    "wp_bbox_2d": bbox_2d,
                    "elevation_mm": round(float(pos_three[1]), 2),
                    "six_dof_backend": dof_backend,
                })
            return wp_out_6dof, out_obj_path
    except Exception as e:
        print(f"  [!] 6-DoF plugin fallback ({e}), using SAM2 centroid + bimanual rotation.", flush=True)

    # Fallback: 3D multi-axis rotation estimation from mask centroid + hand axis
    n_out = max(len(centroids_2d), n_frames)
    pos_arr = np.zeros((n_out, 3), dtype=np.float64)
    ang_arr = np.zeros((n_out, 3), dtype=np.float64)  # [pitch, yaw, roll]
    valid_idx = [i for i, c in enumerate(centroids_2d) if c is not None]

    for i in range(n_out):
        c_pt = centroids_2d[i] if i < len(centroids_2d) else None
        if c_pt is None and valid_idx:
            nearest = min(valid_idx, key=lambda v: abs(v - i))
            c_pt = centroids_2d[nearest]
            ang_arr[i, 2] = angles_rad[nearest]
        elif c_pt is not None:
            ang_arr[i, 2] = angles_rad[i]
        else:
            c_pt = (cx, cy)

        # Back-project (u, v) at metric depth z_ref -> Three.js coordinates
        x_cam = (c_pt[0] - cx) * z_ref / fx
        y_cam = (c_pt[1] - cy) * z_ref / fy
        p_three = (np.array([x_cam, y_cam, z_ref], dtype=np.float64) - origin) @ M_CV2GL.T
        pos_arr[i] = p_three

        # Couple subtle pitch/yaw to active bimanual hand axis when both hands hold the object
        if i < len(rh_3d) and i < len(lh_3d):
            rh_p = np.asarray(rh_3d[i], dtype=np.float64)
            lh_p = np.asarray(lh_3d[i], dtype=np.float64)
            if np.any(np.abs(rh_p[0]) > 1e-3) and np.any(np.abs(lh_p[0]) > 1e-3):
                axis_lr = rh_p[9] - lh_p[9]
                if np.linalg.norm(axis_lr) > 10.0:
                    ang_arr[i, 1] = float(np.arctan2(axis_lr[2], axis_lr[0])) * 0.5
                    ang_arr[i, 0] = float(np.arctan2(axis_lr[1], np.hypot(axis_lr[0], axis_lr[2]) + 1e-6)) * 0.5

    if n_out >= 9:
        win = min(11, n_out if n_out % 2 == 1 else n_out - 1)
        if win >= 5:
            for ax in range(3):
                pos_arr[:, ax] = savgol_filter(pos_arr[:, ax], win, 2)
                ang_arr[:, ax] = savgol_filter(ang_arr[:, ax], win, 2)

    out_frames: List[Dict] = []
    for i in range(n_out):
        rot = Rot.from_euler("xyz", ang_arr[i])
        quat = rot.as_quat()
        wp_2d, wp_bbox_2d = project_obb_to_norm_2d(
            pos_arr[i], rot.as_matrix(), half_extents, origin, fx, fy, cx, cy, w, h
        )
        out_frames.append({
            "workpiece_pos": [round(float(v), 2) for v in pos_arr[i]],
            "workpiece_quat": [round(float(v), 5) for v in quat],
            "wp_2d": wp_2d,
            "wp_bbox_2d": wp_bbox_2d,
        })

    return out_frames, out_obj_path


def reconstruct_secondary_object_sam2(
    video_path: str,
    bbox_xyxy: List[int],
    best_frame_idx: int,
    dims_mm: List[float],
    out_obj_path: str,
    object_name: str = "",
    object_3d_plugin: str = "auto",
    device: str = "cuda",
) -> Optional[str]:
    """
    Reconstructs a real textured 3D `.obj` mesh for a secondary manipulated object
    (e.g. LH glass jar, screwdriver, spray nozzle, second can) from its cleanest
    Florence-2 keyframe using single-frame SAM-2 segmentation + 360-deg 3D plugins.
    Returns `out_obj_path` on success or `None` if GPU/SAM-2 is unavailable.
    """
    if not os.path.isfile(video_path) or not bbox_xyxy or len(bbox_xyxy) != 4:
        return None
    try:
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(best_frame_idx)))
        ok, bgr = cap.read()
        cap.release()
        if not ok or bgr is None:
            return None

        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in bbox_xyxy]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            return None

        # Segment clean object mask on the keyframe using SAM 2, then IMMEDIATELY unload SAM 2 before Hunyuan3D
        mask_bin = None
        try:
            import gc
            from ultralytics import SAM
            sam_model = SAM("sam2.1_b.pt")
            res = sam_model.predict(bgr, bboxes=[[x0, y0, x1, y1]], verbose=False)
            if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                m_arr = res[0].masks.data[0].cpu().numpy().astype(np.float32)
                mask_bin = (cv2.resize(m_arr, (w, h)) > 0.5).astype(np.uint8)
            del sam_model, res
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            mask_bin = None

        if mask_bin is None or int(mask_bin.sum()) < 100:
            mask_bin = np.zeros((h, w), dtype=np.uint8)
            mask_bin[y0:y1, x0:x1] = 1

        from opsis.object_3d_plugins import reconstruct_object_3d_with_plugins
        mode = "hunyuan3d" if object_3d_plugin == "all" else object_3d_plugin
        res_path, backend = reconstruct_object_3d_with_plugins(
            bgr,
            mask_bin,
            dims_mm,
            out_obj_path,
            object_name=object_name,
            plugin_mode=mode,
        )
        if res_path is not None:
            print(f"  [3D-OBJ-SEC] Reconstructed '{object_name}' via {backend} -> {out_obj_path}", flush=True)
            return res_path
        return None
    except Exception as e:
        print(f"  [!] Secondary object 3D reconstruction skipped for '{object_name}' ({e})", flush=True)
        return None
