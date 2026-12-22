"""
Two-Level 3D Object Reconstruction Plugin Registry (`src/pose_extraction/object_3d_plugins.py`).

Clean, explicit two-level architecture (no silent 2.5D box cheating):
- **Level 1 (`cad_catalog`)**: Verified existing 3D CAD mesh retrieval scaled to exact
  web-grounded metric dimensions `(width, depth, height)` in mm.
- **Level 2 (True 360-deg Generative Image-to-3D GPU Plugins)**:
  Selectable 3-way plugin architecture for benchmarking the top open-source 3D engines
  on the exact same Grounded-SAM-2 RGBA cutout:
    * `hunyuan3d` — Tencent Hunyuan3D-2mini (`hy3dgen`)
    * `triposg`   — VAST-AI TripoSG (`triposg`)
    * `sf3d`      — Stability AI Stable Fast 3D (`sf3d`, with ungated `TripoSR` fallback)
"""

import gc
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh

from opsis.object_mesh_3d_gen import (
    _save_clean_texture_png,
    _try_existing_cad_catalog,
    _try_hunyuan3d_gpu,
    _write_textured_obj,
)

_TRIPOSG_PIPE = None
_TRIPOSG_FAILED = False
_SF3D_MODEL = None
_SF3D_BACKEND = None
_SF3D_FAILED = False


def unload_3d_plugins() -> None:
    """Releases all cached 3D generator pipelines (Hunyuan3D, SF3D, TripoSG, TRELLIS, InstantMesh) from GPU & CPU RAM."""
    global _HY3D_MV_PIPE, _SF3D_MODEL, _TRIPOSG_PIPE, _TRELLIS_PIPE, _INSTANTMESH_PIPE
    for name in ("_HY3D_MV_PIPE", "_SF3D_MODEL", "_TRIPOSG_PIPE", "_TRELLIS_PIPE", "_INSTANTMESH_PIPE"):
        if globals().get(name) is not None:
            globals()[name] = None
    try:
        import opsis.object_mesh_3d_gen as _mgen
        if getattr(_mgen, "_HUNYUAN_PIPE", None) is not None:
            _mgen._HUNYUAN_PIPE = None
    except Exception:
        pass
    _free_gpu_memory()


def _free_gpu_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _ensure_repo_on_syspath(repo_dir: str) -> None:
    if os.path.isdir(repo_dir) and repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def _install_marching_cubes_shims() -> None:
    """
    Provides lightweight scikit-image marching-cubes drop-in shims for `torchmcubes`
    (used by TripoSR) and `diso` (used by TripoSG) when compiled CUDA C++ wheels are
    unavailable on Python 3.13 Colab runtimes.
    """
    import types

    def _mc_fn(volume, threshold: float = 0.0):
        import torch
        from skimage.measure import marching_cubes

        vol_np = volume.detach().float().cpu().numpy() if hasattr(volume, "detach") else np.asarray(volume, dtype=np.float32)
        verts, faces, _, _ = marching_cubes(vol_np, level=float(threshold))
        return torch.from_numpy(verts.copy()).float(), torch.from_numpy(faces.copy()).long()

    if "torchmcubes" not in sys.modules:
        try:
            import torchmcubes  # noqa: F401
        except Exception:
            mod = types.ModuleType("torchmcubes")
            mod.marching_cubes = _mc_fn
            sys.modules["torchmcubes"] = mod

    if "diso" not in sys.modules:
        try:
            import diso  # noqa: F401
        except Exception:
            class _DiffMCFallback:
                def __init__(self, dtype=None):
                    self.dtype = dtype

                def to(self, *args, **kwargs):
                    return self

                def cuda(self, *args, **kwargs):
                    return self

                def cpu(self):
                    return self

                def eval(self):
                    return self

                def __call__(self, sdf, isovalue=0.0, normalize=True, **kwargs):
                    import torch
                    v, f = _mc_fn(sdf, isovalue)
                    if normalize:
                        shape = sdf.shape
                        scale = torch.tensor([max(s - 1, 1) for s in shape], dtype=torch.float32)
                        v = (v / scale) * 2.0 - 1.0
                    if hasattr(sdf, "device"):
                        v = v.to(sdf.device)
                        f = f.to(sdf.device)
                    return v, f

            mod = types.ModuleType("diso")
            mod.DiffMC = _DiffMCFallback
            mod.DiffDMC = _DiffMCFallback
            sys.modules["diso"] = mod


def _rescale_and_export_3d_mesh(
    mesh: "trimesh.Trimesh",
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> str:
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    mesh.vertices -= mesh.bounding_box.centroid
    ext = np.maximum(mesh.extents, 1e-4)
    w_mm, d_mm, h_mm = float(target_dims_mm[0]), float(target_dims_mm[1]), float(target_dims_mm[2])
    # Isotropic (uniform) scaling preserves the generative 3D model's natural thickness & proportions!
    # Never stretch X/Y/Z independently (which inflates thin knives/controllers to 3x thickness).
    target_max = max(w_mm, d_mm, h_mm, 10.0)
    uniform_scale = target_max / float(np.max(ext))
    mesh.vertices *= uniform_scale

    png_path = os.path.splitext(out_obj_path)[0] + ".png"
    _save_clean_texture_png(bgr_frame, obj_mask, png_path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
    ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    us = np.clip((verts[:, 0] - xmin) / max(xmax - xmin, 1e-3), 0.0, 1.0)
    vs = np.clip((verts[:, 1] - ymin) / max(ymax - ymin, 1e-3), 0.0, 1.0)
    return _write_textured_obj(verts, np.column_stack([us, vs]), faces, out_obj_path, os.path.basename(png_path))


def _make_rgba_cutout_pil(bgr_frame: np.ndarray, obj_mask: np.ndarray):
    from PIL import Image

    ys, xs = np.where(obj_mask > 0)
    if len(xs) < 100:
        return None
    x0, x1 = max(0, int(xs.min()) - 8), min(bgr_frame.shape[1], int(xs.max()) + 8)
    y0, y1 = max(0, int(ys.min()) - 8), min(bgr_frame.shape[0], int(ys.max()) + 8)
    crop_rgb = cv2.cvtColor(bgr_frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    alpha = ((obj_mask[y0:y1, x0:x1] > 0).astype(np.uint8)) * 255
    return Image.fromarray(np.dstack([crop_rgb, alpha]), mode="RGBA")


def _make_square_padded_rgb(
    pil_rgba,
    bg_color=(255, 255, 255),
    size: int = 512,
    pad_ratio: float = 0.14,
):
    """Centers an RGBA cutout on a clean square solid-color background (preserves aspect ratio)."""
    from PIL import Image

    rgba = pil_rgba.convert("RGBA")
    w, h = rgba.size
    inner = max(32, int(round(size * (1.0 - 2.0 * pad_ratio))))
    scale = min(inner / max(w, 1), inner / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = rgba.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (*bg_color, 255))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (ox, oy), resized)
    return canvas.convert("RGB")


from contextlib import contextmanager


@contextmanager
def _isolated_repo_src(repo_dir: str):
    """
    Temporarily isolates `sys.modules['src*']` and `sys.path[0]` to `repo_dir` so
    external repos with a top-level `src/` package (like InstantMesh) never collide
    with Opsis's own `/content/Opsis/src/` package.
    """
    saved_mods = {k: sys.modules.pop(k) for k in list(sys.modules.keys()) if k == "src" or k.startswith("src.")}
    old_path = list(sys.path)
    sys.path.insert(0, repo_dir)
    try:
        yield
    finally:
        for k in list(sys.modules.keys()):
            if k == "src" or k.startswith("src."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = old_path


_PLUGIN_FAILURE_REASONS: Dict[str, str] = {}


def get_plugin_failure_summary() -> Dict[str, str]:
    """Returns `{plugin_id: error_message}` for any 3D plugins that failed to load."""
    return dict(_PLUGIN_FAILURE_REASONS)


def _extract_trimesh_from_output(out) -> Optional["trimesh.Trimesh"]:
    """Converts common generative 3D outputs (Trimesh, Scene, or (verts, faces)) to Trimesh."""
    if isinstance(out, trimesh.Trimesh):
        return out
    if isinstance(out, trimesh.Scene):
        return trimesh.util.concatenate(tuple(out.geometry.values()))
    if hasattr(out, "meshes") and out.meshes:
        return _extract_trimesh_from_output(out.meshes[0])
    if hasattr(out, "samples") and out.samples:
        return _extract_trimesh_from_output(out.samples[0])
    if isinstance(out, (tuple, list)) and len(out) >= 2:
        v, f = out[0], out[1]
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        if hasattr(f, "detach"):
            f = f.detach().cpu().numpy()
        v_np = np.asarray(v, dtype=np.float32)
        f_np = np.asarray(f, dtype=np.int64)
        if v_np.ndim == 2 and v_np.shape[1] == 3 and f_np.ndim == 2 and f_np.shape[1] == 3:
            return trimesh.Trimesh(vertices=v_np, faces=f_np, process=False)
    if isinstance(out, (tuple, list)) and len(out) == 1:
        return _extract_trimesh_from_output(out[0])
    return None


def _plugin_triposg(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> Optional[str]:
    """Level-2 Plugin: VAST-AI TripoSG 360-deg Image-to-3D on CUDA GPU."""
    global _TRIPOSG_PIPE, _TRIPOSG_FAILED
    if _TRIPOSG_FAILED:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        _ensure_repo_on_syspath("/content/TripoSG")
        _install_marching_cubes_shims()
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline

        pil_img = _make_rgba_cutout_pil(bgr_frame, obj_mask)
        if pil_img is None:
            return None
        triposg_rgb = _make_square_padded_rgb(pil_img, bg_color=(255, 255, 255), size=512, pad_ratio=0.14)
        if _TRIPOSG_PIPE is None:
            from huggingface_hub import snapshot_download
            print("  [3D-PLUGIN:triposg] Loading VAST-AI/TripoSG on CUDA GPU...", flush=True)
            local_dir = snapshot_download("VAST-AI/TripoSG")
            _TRIPOSG_PIPE = TripoSGPipeline.from_pretrained(local_dir).to("cuda", dtype=torch.float16)
        else:
            _TRIPOSG_PIPE.to("cuda")
        print("  [3D-PLUGIN:triposg] Running TripoSG 360-deg Image-to-3D...", flush=True)
        with torch.no_grad():
            try:
                out = _TRIPOSG_PIPE(image=triposg_rgb, num_inference_steps=25, guidance_scale=7.0)
            except TypeError:
                out = _TRIPOSG_PIPE(image=triposg_rgb, num_inference_steps=25)
        mesh_out = _extract_trimesh_from_output(out)
        if mesh_out is None or len(mesh_out.vertices) < 10:
            raise RuntimeError(f"Unexpected TripoSG output type: {type(out).__name__}")
        print(f"  [OK] TripoSG 360-deg mesh generated ({len(mesh_out.vertices)} verts)!", flush=True)
        res = _rescale_and_export_3d_mesh(mesh_out, bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        _free_gpu_memory()
        return res
    except Exception as e:
        _PLUGIN_FAILURE_REASONS["triposg"] = str(e)
        print(f"  [!] TripoSG plugin unavailable ({e}), skipping on remaining clips.", flush=True)
        _TRIPOSG_FAILED = True
        return None


def _plugin_sf3d(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> Optional[str]:
    """
    Level-2 Plugin: Stability AI Stable Fast 3D (`sf3d`) on CUDA GPU,
    with automatic ungated Stability AI `TripoSR` (`tsr`) fallback when no HF_TOKEN
    is configured for the gated `stabilityai/stable-fast-3d` repository.
    """
    global _SF3D_MODEL, _SF3D_BACKEND, _SF3D_FAILED
    if _SF3D_FAILED:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        _ensure_repo_on_syspath("/content/stable-fast-3d")
        _ensure_repo_on_syspath("/content/TripoSR")
        _install_marching_cubes_shims()

        pil_img = _make_rgba_cutout_pil(bgr_frame, obj_mask)
        if pil_img is None:
            return None

        if _SF3D_MODEL is None:
            # Try SF3D first if installed and HF_TOKEN is available (or cached locally)
            try:
                from sf3d.system import SF3D
                print("  [3D-PLUGIN:sf3d] Loading Stability AI SF3D on CUDA GPU...", flush=True)
                _SF3D_MODEL = SF3D.from_pretrained(
                    "stabilityai/stable-fast-3d",
                    config_name="config.yaml",
                    weight_name="model.safetensors",
                ).to("cuda")
                _SF3D_MODEL.eval()
                _SF3D_BACKEND = "sf3d"
            except Exception as sf_err:
                print(f"  [!] SF3D gated/unavailable ({sf_err}), trying ungated Stability AI TripoSR...", flush=True)
                from tsr.system import TSR
                _SF3D_MODEL = TSR.from_pretrained(
                    "stabilityai/TripoSR",
                    config_name="config.yaml",
                    weight_name="model.ckpt",
                )
                _SF3D_MODEL.renderer.set_chunk_size(8192)
                _SF3D_MODEL.to("cuda")
                _SF3D_BACKEND = "triposr"
        else:
            _SF3D_MODEL.to("cuda")

        if _SF3D_BACKEND == "sf3d":
            print("  [3D-PLUGIN:sf3d] Running SF3D 360-deg reconstruction...", flush=True)
            with torch.no_grad():
                meshes, _ = _SF3D_MODEL.run_image([pil_img], bake_resolution=512, remesh="none")
            mesh_out = meshes[0]
        else:
            print("  [3D-PLUGIN:sf3d/triposr] Running TripoSR 360-deg reconstruction...", flush=True)
            # Composite RGBA cutout onto square neutral 50% gray background so TripoSR never sees raw wall/table pixels!
            triposr_rgb = _make_square_padded_rgb(pil_img, bg_color=(127, 127, 127), size=512, pad_ratio=0.14)
            with torch.no_grad():
                scene_codes = _SF3D_MODEL([triposr_rgb], device="cuda")
                meshes = _SF3D_MODEL.extract_mesh(scene_codes, has_vertex_color=False, resolution=192)
            mesh_out = meshes[0]

        print(f"  [OK] {_SF3D_BACKEND.upper()} 360-deg mesh generated ({len(mesh_out.vertices)} verts)!", flush=True)
        res = _rescale_and_export_3d_mesh(mesh_out, bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        _free_gpu_memory()
        return res
    except Exception as e:
        _PLUGIN_FAILURE_REASONS["sf3d"] = str(e)
        print(f"  [!] SF3D/TripoSR plugin unavailable ({e}), skipping on remaining clips.", flush=True)
        _SF3D_FAILED = True
        return None


_TRELLIS_PIPE = None
_TRELLIS_FAILED = False


def _install_kaolin_shim() -> None:
    """Provides a lightweight pure-PyTorch `kaolin` package shim for TRELLIS FlexiCubes on Python 3.13 Colab."""
    if "kaolin" in sys.modules and getattr(sys.modules["kaolin"], "__path__", None) is not None:
        return
    try:
        import kaolin  # noqa: F401
        if getattr(kaolin, "__path__", None) is not None:
            return
    except Exception:
        pass
    import types

    def _index_vertices_by_faces(vertices_features, faces):
        # vertices_features: (B, V, C), faces: (F, 3) -> (B, F, 3, C)
        return vertices_features[:, faces.long()]

    def _mk_pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    kaolin_mod = _mk_pkg("kaolin")
    ops_mod = _mk_pkg("kaolin.ops")
    mesh_mod = types.ModuleType("kaolin.ops.mesh")
    mesh_mod.index_vertices_by_faces = _index_vertices_by_faces
    utils_mod = _mk_pkg("kaolin.utils")
    testing_mod = types.ModuleType("kaolin.utils.testing")
    testing_mod.check_tensor = lambda *a, **k: True
    ops_mod.mesh = mesh_mod
    utils_mod.testing = testing_mod
    kaolin_mod.ops = ops_mod
    kaolin_mod.utils = utils_mod
    sys.modules["kaolin"] = kaolin_mod
    sys.modules["kaolin.ops"] = ops_mod
    sys.modules["kaolin.ops.mesh"] = mesh_mod
    sys.modules["kaolin.utils"] = utils_mod
    sys.modules["kaolin.utils.testing"] = testing_mod


def _plugin_trellis(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
    crops_rgba: Optional[List[np.ndarray]] = None,
) -> Optional[str]:
    """Optional Level-2 Plugin: Microsoft TRELLIS 360-deg Image-to-3D (native multi-image when >=2 views)."""
    global _TRELLIS_PIPE, _TRELLIS_FAILED
    if _TRELLIS_FAILED:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        os.environ.setdefault("SPCONV_ALGO", "native")
        os.environ.setdefault("ATTN_BACKEND", "sdpa")
        os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
        _ensure_repo_on_syspath("/content/TRELLIS")
        _install_marching_cubes_shims()
        _install_kaolin_shim()
        from PIL import Image
        from trellis.pipelines import TrellisImageTo3DPipeline

        pil_imgs = []
        for c in (crops_rgba or [])[:4]:
            if c is not None and getattr(c, "ndim", 0) == 3 and c.shape[0] >= 16 and c.shape[1] >= 16:
                raw_p = Image.fromarray(c[:, :, :4] if c.shape[2] == 4 else c[:, :, :3])
                pil_imgs.append(_make_square_padded_rgb(raw_p, bg_color=(255, 255, 255), size=512, pad_ratio=0.12))
        if not pil_imgs:
            p0 = _make_rgba_cutout_pil(bgr_frame, obj_mask)
            if p0 is None:
                return None
            pil_imgs = [_make_square_padded_rgb(p0, bg_color=(255, 255, 255), size=512, pad_ratio=0.12)]
        if _TRELLIS_PIPE is None:
            import json as _json
            from huggingface_hub import snapshot_download
            print("  [3D-PLUGIN:trellis] Loading Microsoft TRELLIS (mesh-only, no Gaussian Splatting) on CUDA GPU...", flush=True)
            local_dir = snapshot_download("microsoft/TRELLIS-image-large")
            # Build a lightweight mesh-only staging dir stripping `slat_decoder_gs` / `slat_decoder_rf`
            # so TRELLIS never imports `diff_gaussian_rasterization` and saves ~3 GB VRAM on T4.
            stage_dir = "/tmp/trellis_mesh_only"
            os.makedirs(stage_dir, exist_ok=True)
            ckpts_link = os.path.join(stage_dir, "ckpts")
            if not os.path.exists(ckpts_link):
                os.symlink(os.path.join(local_dir, "ckpts"), ckpts_link)
            with open(os.path.join(local_dir, "pipeline.json"), "r", encoding="utf-8") as f:
                cfg_j = _json.load(f)
            models_dict = cfg_j.get("args", {}).get("models", {})
            for drop_k in ("slat_decoder_gs", "slat_decoder_rf"):
                models_dict.pop(drop_k, None)
            with open(os.path.join(stage_dir, "pipeline.json"), "w", encoding="utf-8") as f:
                _json.dump(cfg_j, f, indent=2)
            _TRELLIS_PIPE = TrellisImageTo3DPipeline.from_pretrained(stage_dir)
            _TRELLIS_PIPE.cuda()
        else:
            _TRELLIS_PIPE.cuda()
        if len(pil_imgs) >= 2 and hasattr(_TRELLIS_PIPE, "run_multi_image"):
            print(f"  [3D-PLUGIN:trellis] Running Microsoft TRELLIS native multi-view ({len(pil_imgs)} views)...", flush=True)
            outputs = _TRELLIS_PIPE.run_multi_image(pil_imgs, seed=1, formats=["mesh"])
        else:
            print("  [3D-PLUGIN:trellis] Running Microsoft TRELLIS 360-deg Image-to-3D...", flush=True)
            outputs = _TRELLIS_PIPE.run(pil_imgs[0], seed=1, formats=["mesh"])
        mesh_out = outputs["mesh"][0].to_trimesh()
        print(f"  [OK] TRELLIS 360-deg mesh generated ({len(mesh_out.vertices)} verts)!", flush=True)
        res = _rescale_and_export_3d_mesh(mesh_out, bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        _free_gpu_memory()
        return res
    except Exception as e:
        _PLUGIN_FAILURE_REASONS["trellis"] = str(e)
        print(f"  [!] TRELLIS plugin unavailable ({e}), skipping on remaining clips.", flush=True)
        _TRELLIS_FAILED = True
        return None


_INSTANTMESH_PIPE = None
_INSTANTMESH_FAILED = False


def _patch_instantmesh_zero123plus_for_modern_diffusers(repo_dir: str) -> None:
    """Patches minor diffusers>=0.30 API drift inside InstantMesh's zero123plus/pipeline.py."""
    p = os.path.join(repo_dir, "zero123plus", "pipeline.py")
    if not os.path.isfile(p):
        return
    try:
        txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        changed = False
        # Replace deprecated diffusers.utils.randn_tensor import path if present
        if "from diffusers.utils import" in txt and "randn_tensor" in txt and "diffusers.utils.torch_utils" not in txt:
            txt = txt.replace(
                "from diffusers.utils import ",
                "from diffusers.utils.torch_utils import randn_tensor\nfrom diffusers.utils import ",
            )
            changed = True
        if changed:
            open(p, "w", encoding="utf-8").write(txt)
    except Exception:
        pass


def _plugin_instantmesh(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> Optional[str]:
    """
    Level-2 Plugin: TencentARC InstantMesh (the single-frame 3D reconstruction
    backbone used inside EasyHOI) via Zero123++ 6-view diffusion + LRM FlexiCubes.
    Runs with isolated `sys.modules['src']` so it never collides with Opsis's `src/`.
    """
    global _INSTANTMESH_PIPE, _INSTANTMESH_FAILED
    if _INSTANTMESH_FAILED:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        repo_dir = "/content/InstantMesh"
        if not os.path.isdir(repo_dir):
            raise FileNotFoundError(f"InstantMesh repo not found: {repo_dir}")
        _patch_instantmesh_zero123plus_for_modern_diffusers(repo_dir)
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

        pil_img = _make_rgba_cutout_pil(bgr_frame, obj_mask)
        if pil_img is None:
            return None
        # Zero123++ expects a 320x320 square RGB image on a clean white background
        im_rgb = _make_square_padded_rgb(pil_img, bg_color=(255, 255, 255), size=320, pad_ratio=0.14)

        with _isolated_repo_src(repo_dir):
            from src.utils.camera_util import get_zero123plus_input_cameras

            if _INSTANTMESH_PIPE is None:
                print("  [3D-PLUGIN:instantmesh] Loading Zero123++ / InstantMesh on CUDA GPU...", flush=True)
                from omegaconf import OmegaConf
                from src.utils.train_util import instantiate_from_config
                from huggingface_hub import hf_hub_download

                cfg_p = os.path.join(repo_dir, "configs", "instant-mesh-large.yaml")
                if not os.path.isfile(cfg_p):
                    raise FileNotFoundError(f"InstantMesh config not found: {cfg_p}")
                cfg = OmegaConf.load(cfg_p)
                # Cap FlexiCubes isosurface resolution to 128 on <=16GB GPUs (cuts extract_mesh VRAM by 3.4x: 15GB -> ~4.4GB)
                try:
                    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)
                    if total_vram_gb < 20.0:
                        if "params" in cfg.model_config:
                            if "isosurface_resolution" in cfg.model_config.params:
                                cfg.model_config.params.isosurface_resolution = 128
                            if "grid_res" in cfg.model_config.params:
                                cfg.model_config.params.grid_res = 128
                except Exception:
                    pass
                mv_pipe = DiffusionPipeline.from_pretrained(
                    "sudo-ai/zero123plus-v1.2",
                    custom_pipeline=os.path.join(repo_dir, "zero123plus"),
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                )
                mv_pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                    mv_pipe.scheduler.config, timestep_spacing="trailing"
                )
                # Load InstantMesh's official white-background fine-tuned Zero123++ UNet
                # (without this, stock Zero123++ outputs gray backgrounds that LRM turns into cubes!).
                unet_ckpt = hf_hub_download("TencentARC/InstantMesh", "diffusion_pytorch_model.bin")
                unet_sd = torch.load(unet_ckpt, map_location="cpu", weights_only=False)
                mv_pipe.unet.load_state_dict(unet_sd, strict=True)
                del unet_sd
                gc.collect()
                lrm = instantiate_from_config(cfg.model_config)
                ckpt_p = hf_hub_download("TencentARC/InstantMesh", "instant_mesh_large.ckpt")
                ckpt_raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                sd = {k[14:]: v for k, v in ckpt_raw["state_dict"].items() if k.startswith("lrm_generator.")}
                del ckpt_raw
                lrm.load_state_dict(sd, strict=True)
                del sd
                gc.collect()
                lrm = lrm.eval()
                _INSTANTMESH_PIPE = (mv_pipe, lrm)

            mv_pipe, lrm = _INSTANTMESH_PIPE
            print("  [3D-PLUGIN:instantmesh] Running InstantMesh single-frame 3D (Zero123++ -> LRM)...", flush=True)
            # Stage 1: Zero123++ 6-view diffusion on GPU, then offload to CPU to save T4 VRAM
            mv_pipe.to("cuda")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                mv_out = mv_pipe(im_rgb, num_inference_steps=28).images[0]
            mv_pipe.to("cpu")
            _free_gpu_memory()

            # Split 3x2 Zero123++ grid into 6 views resized cleanly to 320x320
            arr = np.asarray(mv_out, dtype=np.float32) / 255.0
            H_g, W_g = arr.shape[:2]
            h_t, w_t = H_g // 3, W_g // 2
            views = []
            for r in range(3):
                for c in range(2):
                    v = arr[r * h_t : (r + 1) * h_t, c * w_t : (c + 1) * w_t]
                    if v.shape[0] != 320 or v.shape[1] != 320:
                        v = cv2.resize(v, (320, 320), interpolation=cv2.INTER_AREA)
                    views.append(torch.from_numpy(v).permute(2, 0, 1))
            imgs_t = torch.stack(views, dim=0).unsqueeze(0).to("cuda", dtype=torch.float16)
            cams = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to("cuda", dtype=torch.float16)

            # Stage 2: Run LRM `forward_planes` AND triplane MLP queries in FP16 autocast (~7.5 GB, fits T4 15 GB),
            # while forcing ONLY the final FlexiCubes `get_mesh` / `isosurface` step into FP32 so `index_add_`
            # never hits `self (Float) and source (Half)` mismatch.
            lrm.to("cuda")
            if getattr(lrm, "geometry", None) is None or not getattr(lrm, "_fc_ready", False):
                lrm.init_flexicubes_geometry("cuda", fovy=30.0)
                geom = getattr(lrm, "geometry", None)
                if geom is not None:
                    def _wrap_fp32(fn):
                        def _wrapped(*args, **kwargs):
                            def _to_f32(x):
                                return x.float() if (isinstance(x, torch.Tensor) and x.is_floating_point()) else x
                            args32 = tuple(_to_f32(a) for a in args)
                            kw32 = {k: _to_f32(v) for k, v in kwargs.items()}
                            with torch.amp.autocast("cuda", enabled=False):
                                return fn(*args32, **kw32)
                        return _wrapped
                    for _attr in ("get_mesh", "isosurface"):
                        if hasattr(geom, _attr) and callable(getattr(geom, _attr)):
                            setattr(geom, _attr, _wrap_fp32(getattr(geom, _attr)))
                    if hasattr(geom, "flexicubes") and callable(geom.flexicubes):
                        geom.flexicubes = _wrap_fp32(geom.flexicubes)
                lrm._fc_ready = True
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                planes = lrm.forward_planes(imgs_t, cams)
                del imgs_t, cams
                torch.cuda.empty_cache()
                mesh_raw = lrm.extract_mesh(planes, use_texture_map=False)
                v0, f0 = mesh_raw[0], mesh_raw[1]
                verts_m = v0.detach().float().cpu().numpy() if hasattr(v0, "detach") else np.asarray(v0, dtype=np.float32)
                faces_m = f0.detach().cpu().numpy() if hasattr(f0, "detach") else np.asarray(f0, dtype=np.int64)
                del planes, mesh_raw
            lrm.to("cpu")

        mesh_out = trimesh.Trimesh(vertices=verts_m, faces=faces_m, process=False)
        print(f"  [OK] InstantMesh 360-deg mesh generated ({len(mesh_out.vertices)} verts)!", flush=True)
        res = _rescale_and_export_3d_mesh(mesh_out, bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        _free_gpu_memory()
        return res
    except Exception as e:
        _PLUGIN_FAILURE_REASONS["instantmesh"] = str(e)
        print(f"  [!] InstantMesh plugin unavailable ({e}), skipping on remaining clips.", flush=True)
        _INSTANTMESH_FAILED = True
        return None


LEVEL2_GENERATIVE_PLUGINS: Dict[str, Callable] = {
    "hunyuan3d": _try_hunyuan3d_gpu,
    "triposg": _plugin_triposg,
    "sf3d": _plugin_sf3d,
}


def reconstruct_object_3d_with_plugins(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
    object_name: str = "",
    plugin_mode: str = "auto",
) -> Tuple[Optional[str], str]:
    """
    Executes the clean 2-Level 3D Object Reconstruction pipeline:
      - Level 1 (`cad_catalog`): verified CAD asset match scaled to exact metric dims
      - Level 2 (`hunyuan3d` / `triposg` / `sf3d`): true 360-deg generative Image-to-3D on GPU
      - Benchmark mode (`all`): runs ALL 3 Level-2 plugins (+ Level-1 CAD if matched) and
        exports side-by-side variants (`*_workpiece_hunyuan3d.obj`, `*_workpiece_triposg.obj`,
        `*_workpiece_sf3d.obj`, `*_workpiece_cad.obj`) for live 1-click 3D comparison
        inside Praxis Studio!

    Returns `(out_obj_path, backend_used)` or `(None, "failed")` if no plugin succeeded.
    """
    os.makedirs(os.path.dirname(out_obj_path), exist_ok=True)
    base_no_ext = os.path.splitext(out_obj_path)[0]

    # Benchmark mode: run ALL 3 plugins and write side-by-side variant .obj files for Studio switcher
    if plugin_mode == "all":
        import shutil
        succeeded: List[Tuple[str, str]] = []
        if object_name:
            cad_var = f"{base_no_ext}_cad.obj"
            if _try_existing_cad_catalog(object_name, target_dims_mm, bgr_frame, obj_mask, cad_var) is not None:
                succeeded.append(("level1_cad", cad_var))
        for pname, fn in LEVEL2_GENERATIVE_PLUGINS.items():
            var_path = f"{base_no_ext}_{pname}.obj"
            if fn(bgr_frame, obj_mask, target_dims_mm, var_path) is not None:
                succeeded.append((f"level2_{pname}", var_path))
            _free_gpu_memory()
        if succeeded:
            # Copy best variant to primary `out_obj_path` (plus .png/.mtl)
            best_name, best_path = succeeded[0]
            for ext in (".obj", ".png", ".mtl"):
                src_f = os.path.splitext(best_path)[0] + ext
                dst_f = base_no_ext + ext
                if os.path.isfile(src_f) and src_f != dst_f:
                    shutil.copy2(src_f, dst_f)
            return out_obj_path, "+".join(s[0] for s in succeeded)
        return None, "failed"

    # Level 1: Verified CAD asset match (unless user explicitly forced a specific generative plugin)
    if plugin_mode in ("auto", "cad_catalog") and object_name:
        cad_res = _try_existing_cad_catalog(object_name, target_dims_mm, bgr_frame, obj_mask, out_obj_path)
        if cad_res is not None:
            return cad_res, "level1_cad_catalog"

    # Level 2: True 360-deg Generative Image-to-3D plugin(s)
    if plugin_mode == "hunyuan3d":
        # Primary Hunyuan3D-2mini with TripoSG as primary fallback (SF3D/TripoSR secondary)
        order = ["hunyuan3d", "triposg", "sf3d"]
    elif plugin_mode == "triposg":
        order = ["triposg", "hunyuan3d", "sf3d"]
    elif plugin_mode in LEVEL2_GENERATIVE_PLUGINS:
        order = [plugin_mode]
    elif plugin_mode == "trellis":
        res = _plugin_trellis(bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        return (res, "level2_trellis") if res is not None else (None, "failed")
    else:
        order = ["hunyuan3d", "triposg", "sf3d"]

    for name in order:
        fn = LEVEL2_GENERATIVE_PLUGINS[name]
        res = fn(bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        if res is not None:
            return res, f"level2_{name}"

    return None, "failed"


_HY3D_MV_PIPE = None
_HY3D_MV_FAILED = False


def _try_hunyuan3d_mv_gpu(
    crops_rgba: List[np.ndarray],
    target_dims_mm: List[float],
    out_obj_path: str,
) -> Optional[str]:
    """
    SOTA Multi-View Native 3D Generator: Tencent `Hunyuan3D-2mv` (`tencent/Hunyuan3D-2mv`).
    Feeds up to 4 real harvested views (`front`, `back`, `left`, `right`) directly into
    the multi-view DiT shape generator to eliminate back-face hallucination.
    """
    global _HY3D_MV_PIPE, _HY3D_MV_FAILED
    if _HY3D_MV_FAILED or len(crops_rgba) < 2:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)
        if total_vram_gb < 18.0:
            print(
                f"  [3D-PLUGIN:hunyuan3d-2mv] Skipping 2mv on {total_vram_gb:.1f} GB GPU (requires >=18 GB VRAM; using Hunyuan3D-2mini + 6-Face Bake).",
                flush=True,
            )
            _HY3D_MV_FAILED = True
            return None
        _free_gpu_memory()
        from PIL import Image
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        if _HY3D_MV_PIPE is None:
            print("  [3D-PLUGIN:hunyuan3d-2mv] Loading native Multi-View Hunyuan3D-2mv on CUDA GPU...", flush=True)
            _HY3D_MV_PIPE = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2mv",
                subfolder="hunyuan3d-dit-v2-mv-turbo",
                variant="fp16",
            )

        view_keys = ["front", "back", "left", "right"]
        mv_images = {}
        for k, crop in zip(view_keys, crops_rgba[:4]):
            if crop is None:
                continue
            rgb = crop[:, :, :3].astype(np.float32)
            if crop.shape[2] == 4:
                alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
                rgb = rgb * alpha + 255.0 * (1.0 - alpha)
            mv_images[k] = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

        if len(mv_images) < 2:
            return None

        print(f"  [3D-PLUGIN:hunyuan3d-2mv] Running native {len(mv_images)}-view 3D generation...", flush=True)
        mesh_out = _HY3D_MV_PIPE(image=mv_images, num_inference_steps=15, octree_resolution=192)[0]
        bgr0 = cv2.cvtColor(crops_rgba[0][:, :, :3], cv2.COLOR_RGB2BGR)
        m0 = (crops_rgba[0][:, :, 3] > 127).astype(np.uint8) * 255 if crops_rgba[0].shape[2] == 4 else np.full(bgr0.shape[:2], 255, dtype=np.uint8)
        res = _rescale_and_export_3d_mesh(mesh_out, bgr0, m0, target_dims_mm, out_obj_path)
        _free_gpu_memory()
        return res
    except Exception as e:
        print(f"  [!] Hunyuan3D-2mv unavailable ({e}), falling back to single-view Hunyuan3D-2mini/SF3D.", flush=True)
        _HY3D_MV_FAILED = True
        return None


def _select_cleanest_crop_for_3d(crops_rgba: List[np.ndarray]) -> np.ndarray:
    """
    Picks the single cleanest, least hand-occluded, sharpest RGBA crop across all
    harvested views for single-view Image-to-3D (`Hunyuan3D-2mini` / `SF3D`):
      - Rewards high foreground fill (unoccluded silhouette, no thumb slicing the object),
      - Rewards high Laplacian sharpness (zero motion blur),
      - Rewards a single connected foreground component (penalizes hand-split masks).
    """
    if len(crops_rgba) <= 1:
        return crops_rgba[0]
    best_crop = crops_rgba[0]
    best_score = -1.0
    for c in crops_rgba:
        rgb = c[:, :, :3]
        h, w = rgb.shape[:2]
        if h < 16 or w < 16:
            continue
        alpha = (c[:, :, 3] > 127).astype(np.uint8) if c.shape[2] == 4 else np.ones((h, w), dtype=np.uint8)
        fg_ratio = float(np.mean(alpha))
        if fg_ratio < 0.08:
            continue
        # Connected components: a thumb cutting across a padlock splits the mask into >=2 large blobs
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(alpha, connectivity=8)
        if n_lbl > 1:
            areas = sorted([int(stats[k, cv2.CC_STAT_AREA]) for k in range(1, n_lbl)], reverse=True)
            solidity = float(areas[0]) / max(1.0, float(sum(areas)))
        else:
            solidity = 1.0
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sharp = min(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 800.0) / 800.0
        # Prefer centered, non-cropped silhouettes with solid alpha and crisp focus
        score = (0.45 * solidity) + (0.35 * min(fg_ratio / 0.65, 1.0)) + (0.20 * sharp)
        if score > best_score:
            best_score = score
            best_crop = c
    return best_crop


def _prefers_procedural_cad(object_name: str) -> bool:
    """Routes clean geometric/prismatic objects to Gemini 3.5 Flash CAD in `hybrid` mode."""
    import re
    q = (object_name or "").lower()
    cad_keywords = (
        "box", "packaging", "carton", "sleeve", "case", "container", "card", "manual",
        "brochure", "book", "scale", "jar", "bottle", "spray", "can", "wd-40", "cube",
        "rubik", "deck", "keyboard", "tray", "tablet", "phone",
    )
    # Use word-boundary matching so e.g. 'can' never matches 'american'!
    return any(re.search(rf"\b{re.escape(kw)}\b", q) for kw in cad_keywords)


_LAST_VARIANT_SCORES: Dict[str, List[Dict]] = {}


def get_last_variant_scores(out_obj_path: str) -> List[Dict]:
    """Returns per-model `{id, label, url, score}` scores from the most recent `all_models` run."""
    return list(_LAST_VARIANT_SCORES.get(os.path.abspath(out_obj_path), []))


def reconstruct_batch_all_models(
    jobs: List[Dict],
    cache_dir: str = "",
    force_recompute: bool = False,
    enabled_models: Optional[List[str]] = None,
) -> Dict[str, Tuple[Optional[str], str]]:
    """
    Memory-safe MODEL-BY-MODEL `all_models` 3D reconstruction across an entire batch of objects
    with **per-model persistent caching**:
      - Loads ONE heavy GPU 3D model at a time, runs it ONLY on objects that do not already have
        a cached `<clip_id>_<suffix>_<model_id>.obj` in `cache_dir` (unless `force_recompute=True`),
        and completely frees BOTH CPU RAM and GPU VRAM (`unload_3d_plugins()`) before the next model.
      - When all objects already have a cached mesh for a model stage, that GPU model is skipped
        entirely (0s load time, 0 recomputation).
    """
    import shutil
    from opsis.mesh_qa import audit_reconstructed_object_3d
    from opsis.gemini_3d_builder import generate_3d_cad_with_gemini
    from opsis.object_mesh_3d_gen import build_sculpted_textured_obj

    prepared = []
    for job in jobs:
        valid = [c for c in (job.get("crops_rgba") or []) if c is not None and getattr(c, "ndim", 0) == 3]
        if not valid:
            continue
        best_crop = _select_cleanest_crop_for_3d(valid)
        bgr = cv2.cvtColor(best_crop[:, :, :3], cv2.COLOR_RGB2BGR)
        mask = (
            (best_crop[:, :, 3] > 127).astype(np.uint8) * 255
            if best_crop.shape[2] == 4
            else np.full(bgr.shape[:2], 255, dtype=np.uint8)
        )
        out_p = job["out_obj_path"]
        base_no_ext = out_p[:-4] if out_p.lower().endswith(".obj") else out_p
        prepared.append({
            "cid": job.get("cid") or "",
            "out_obj_path": out_p,
            "base_no_ext": base_no_ext,
            "object_name": job.get("object_name") or "",
            "target_dims_mm": job["target_dims_mm"],
            "valid": valid,
            "best_crop": best_crop,
            "bgr": bgr,
            "mask": mask,
            "is_prismatic": _prefers_procedural_cad(job.get("object_name") or ""),
            "candidates": [],
        })

    if not prepared:
        return {}

    # One-time automatic cleanup of legacy gray-background InstantMesh cube caches (preserves all other 5 models)
    if cache_dir and os.path.isdir(cache_dir):
        v2_marker = os.path.join(cache_dir, ".instantmesh_whitebg_v2")
        if not os.path.isfile(v2_marker):
            import glob as _glob
            removed = 0
            for old_f in _glob.glob(os.path.join(cache_dir, "*", "*_instantmesh.*")):
                try:
                    os.remove(old_f)
                    removed += 1
                except Exception:
                    pass
            try:
                open(v2_marker, "w").write("whitebg_unet_v2\n")
            except Exception:
                pass
            if removed:
                print(f"  [CACHE] Cleared {removed} legacy gray-bg InstantMesh cache file(s) for white-bg UNet upgrade.", flush=True)

    model_stages = [
        ("hunyuan3d", "Hunyuan3D-2mv / 2mini", True, lambda it, p: (
            _try_hunyuan3d_mv_gpu(it["valid"], it["target_dims_mm"], p)
            or _try_hunyuan3d_gpu(it["bgr"], it["mask"], it["target_dims_mm"], p)
        )),
        ("sf3d", "TripoSR / SF3D", True, lambda it, p: _plugin_sf3d(it["bgr"], it["mask"], it["target_dims_mm"], p)),
        ("triposg", "TripoSG", True, lambda it, p: _plugin_triposg(it["bgr"], it["mask"], it["target_dims_mm"], p)),
        ("instantmesh", "InstantMesh (EasyHOI)", True, lambda it, p: _plugin_instantmesh(it["bgr"], it["mask"], it["target_dims_mm"], p)),
        ("trellis", "TRELLIS (Multi-View)", True, lambda it, p: _plugin_trellis(it["bgr"], it["mask"], it["target_dims_mm"], p, crops_rgba=it["valid"])),
        ("gemini3d", "Gemini 3D CAD (Multi-View)", False, lambda it, p: generate_3d_cad_with_gemini(
            object_name=it["object_name"] or "Rigid Object",
            target_dims_mm=it["target_dims_mm"],
            out_obj_path=p,
            crops_rgba=it["valid"],
            max_faces=16000,
        )),
        ("silhouette", "Sculpted Silhouette", False, lambda it, p: build_sculpted_textured_obj(
            bgr_frame=it["bgr"],
            obj_mask=it["mask"],
            target_dims_mm=it["target_dims_mm"],
            out_obj_path=p,
            object_name=it["object_name"],
            use_generative_3d=False,
        )),
    ]

    if enabled_models:
        allow_set = {m.strip().lower() for m in enabled_models if m and m.strip()}
        model_stages = [s for s in model_stages if s[0] in allow_set]

    for m_idx, (m_id, m_label, is_gpu_heavy, runner) in enumerate(model_stages, start=1):
        # Partition objects into per-model cache hits vs objects that genuinely need generation
        cached_hits = []
        to_run = []
        for it in prepared:
            var_path = f"{it['base_no_ext']}_{m_id}.obj"
            c_obj = (
                os.path.join(cache_dir, it["cid"], os.path.basename(var_path))
                if (cache_dir and it["cid"] and not force_recompute)
                else ""
            )
            if c_obj and os.path.isfile(c_obj) and os.path.getsize(c_obj) >= 500:
                shutil.copy2(c_obj, var_path)
                for ext in (".mtl", ".png"):
                    src_e = c_obj[:-4] + ext
                    if os.path.isfile(src_e):
                        shutil.copy2(src_e, var_path[:-4] + ext)
                cached_hits.append((it, var_path))
            else:
                to_run.append((it, var_path))

        if not to_run:
            print(
                f"  [ALL-3D STAGE {m_idx}/{len(model_stages)}] {m_label}: all {len(cached_hits)} object(s) restored from per-model cache (0 GPU work)!",
                flush=True,
            )
        else:
            cache_note = f" ({len(cached_hits)} cached, {len(to_run)} missing)" if cached_hits else ""
            print(
                f"  [ALL-3D STAGE {m_idx}/{len(model_stages)}] Running {m_label} across {len(to_run)} object(s){cache_note}...",
                flush=True,
            )

        stage_outputs = list(cached_hits)
        for it, var_path in to_run:
            try:
                built = runner(it, var_path)
            except Exception as run_err:
                print(f"  [!] ALL-3D runner '{m_id}' failed on '{it['object_name']}': {type(run_err).__name__}: {run_err}", flush=True)
                built = None
            if built and os.path.isfile(built):
                # Immediately persist per-model mesh into cache_dir so partial progress is never lost
                if cache_dir and it["cid"]:
                    try:
                        cdir = os.path.join(cache_dir, it["cid"])
                        os.makedirs(cdir, exist_ok=True)
                        shutil.copy2(built, os.path.join(cdir, os.path.basename(built)))
                        for ext in (".mtl", ".png"):
                            src_e = built[:-4] + ext
                            if os.path.isfile(src_e):
                                shutil.copy2(src_e, os.path.join(cdir, os.path.basename(src_e)))
                    except Exception:
                        pass
                stage_outputs.append((it, built))

        for it, built in stage_outputs:
            qa = audit_reconstructed_object_3d(built, it["target_dims_mm"], reference_crop_rgba=it["best_crop"])
            raw_score = float(qa.get("filter_score", 0.5))
            if m_id == "silhouette":
                rank_score = max(0.0, raw_score - 0.18)
            elif m_id == "gemini3d" and not it["is_prismatic"]:
                rank_score = max(0.0, raw_score - 0.14)
            else:
                rank_score = raw_score
            it["candidates"].append({
                "id": m_id,
                "label": m_label,
                "path": built,
                "url": f"/data/models/{os.path.basename(built)}",
                "score": round(raw_score, 3),
                "rank_score": round(rank_score, 3),
            })

        # Immediately free GPU VRAM & CPU RAM before loading the next heavy 3D model!
        if is_gpu_heavy and to_run:
            unload_3d_plugins()

    results_map: Dict[str, Tuple[Optional[str], str]] = {}
    for it in prepared:
        out_p = it["out_obj_path"]
        cands = it["candidates"]
        if cands:
            cands.sort(key=lambda d: d["rank_score"], reverse=True)
            _LAST_VARIANT_SCORES[os.path.abspath(out_p)] = [
                {"id": c["id"], "label": c["label"], "url": c["url"], "score": c["score"]}
                for c in cands
            ]
            win = cands[0]
            shutil.copy2(win["path"], out_p)
            for ext in (".mtl", ".png"):
                src_e = win["path"][:-4] + ext
                if os.path.isfile(src_e):
                    shutil.copy2(src_e, out_p[:-4] + ext)
            summary = ", ".join(f"{c['id']}={c['score']:.2f}" for c in cands)
            print(f"  [ALL-3D] '{it['object_name']}' -> winner={win['label']} ({summary})", flush=True)
            results_map[out_p] = (out_p, f"{win['label']} ({summary})")
        else:
            results_map[out_p] = (None, "failed")
    return results_map


def reconstruct_object_3d_multiview(
    crops_rgba: List[np.ndarray],
    target_dims_mm: List[float],
    out_obj_path: str,
    object_name: str = "",
    plugin_mode: str = "hunyuan3d",
    allow_silhouette_fallback: bool = True,
) -> Tuple[Optional[str], str]:
    """
    Full cascading multi-view 3D reconstruction entry point:
      - `all_models`: Runs ALL available 3D generators (`Hunyuan3D-2mini`, `TripoSR/SF3D`,
        `TripoSG`, `Gemini 3D CAD`) on the cleanest Gemini-selected frame, grades every
        model with 3D Auto-QA, saves per-model `.obj` + scores, and promotes the best one.
      - `gemini3d`: 100% Gemini 3.5 Flash Procedural 3D CAD (<=16k faces, .obj + .mtl, zero GPU)
      - `hybrid`: Routes prismatic/geometric objects to `gemini3d` and organic objects to `Hunyuan3D`
      - `compare`: Runs BOTH `Hunyuan3D` and `gemini3d` side-by-side and promotes the winner
      - `hunyuan3d` / `auto`: `Hunyuan3D-2mv` (if >=18GB VRAM) -> `Hunyuan3D-2mini` -> `SF3D` -> `gemini3d` -> Tier-2 Silhouette
    """
    valid = [c for c in (crops_rgba or []) if c is not None and getattr(c, "ndim", 0) == 3]
    if not valid:
        return None, "failed"

    if plugin_mode == "all_models":
        import shutil
        from opsis.mesh_qa import audit_reconstructed_object_3d
        from opsis.gemini_3d_builder import generate_3d_cad_with_gemini

        base_no_ext = out_obj_path[:-4] if out_obj_path.lower().endswith(".obj") else out_obj_path
        best_crop = _select_cleanest_crop_for_3d(valid)
        bgr = cv2.cvtColor(best_crop[:, :, :3], cv2.COLOR_RGB2BGR)
        mask = (best_crop[:, :, 3] > 127).astype(np.uint8) * 255 if best_crop.shape[2] == 4 else np.full(bgr.shape[:2], 255, dtype=np.uint8)
        is_prismatic = _prefers_procedural_cad(object_name)

        candidates: List[Dict] = []
        from opsis.object_mesh_3d_gen import build_sculpted_textured_obj

        model_runners = [
            ("hunyuan3d", "Hunyuan3D-2mv / 2mini", lambda p: (
                _try_hunyuan3d_mv_gpu(valid, target_dims_mm, p) or _try_hunyuan3d_gpu(bgr, mask, target_dims_mm, p)
            )),
            ("sf3d", "TripoSR / SF3D", lambda p: _plugin_sf3d(bgr, mask, target_dims_mm, p)),
            ("triposg", "TripoSG", lambda p: _plugin_triposg(bgr, mask, target_dims_mm, p)),
            ("trellis", "TRELLIS (Multi-View)", lambda p: _plugin_trellis(bgr, mask, target_dims_mm, p, crops_rgba=valid)),
            ("instantmesh", "InstantMesh (EasyHOI)", lambda p: _plugin_instantmesh(bgr, mask, target_dims_mm, p)),
            ("gemini3d", "Gemini 3D CAD (Multi-View)", lambda p: generate_3d_cad_with_gemini(
                object_name=object_name or "Rigid Object", target_dims_mm=target_dims_mm,
                out_obj_path=p, crops_rgba=valid, max_faces=16000,
            )),
            ("silhouette", "Sculpted Silhouette", lambda p: build_sculpted_textured_obj(
                bgr_frame=bgr, obj_mask=mask, target_dims_mm=target_dims_mm,
                out_obj_path=p, object_name=object_name, use_generative_3d=False,
            )),
        ]
        for m_id, m_label, runner in model_runners:
            var_path = f"{base_no_ext}_{m_id}.obj"
            try:
                built = runner(var_path)
            except Exception as run_err:
                print(f"  [!] ALL-3D runner '{m_id}' failed: {type(run_err).__name__}: {run_err}", flush=True)
                built = None
            if built and os.path.isfile(built):
                qa = audit_reconstructed_object_3d(built, target_dims_mm, reference_crop_rgba=best_crop)
                raw_score = float(qa.get("filter_score", 0.5))
                # Calibrate ranking score so flat extruded silhouette & blocky CAD don't unfairly beat real 360-deg GPU diffusion meshes
                if m_id == "silhouette":
                    rank_score = max(0.0, raw_score - 0.18)
                elif m_id == "gemini3d" and not is_prismatic:
                    rank_score = max(0.0, raw_score - 0.14)
                else:
                    rank_score = raw_score
                candidates.append({
                    "id": m_id,
                    "label": m_label,
                    "path": built,
                    "url": f"/data/models/{os.path.basename(built)}",
                    "score": round(raw_score, 3),
                    "rank_score": round(rank_score, 3),
                })

        if candidates:
            candidates.sort(key=lambda d: d["rank_score"], reverse=True)
            _LAST_VARIANT_SCORES[os.path.abspath(out_obj_path)] = [
                {"id": c["id"], "label": c["label"], "url": c["url"], "score": c["score"]}
                for c in candidates
            ]
            win = candidates[0]
            shutil.copy2(win["path"], out_obj_path)
            for ext in (".mtl", ".png"):
                src_e = win["path"][:-4] + ext
                if os.path.isfile(src_e):
                    shutil.copy2(src_e, out_obj_path[:-4] + ext)
            summary = ", ".join(f"{c['id']}={c['score']:.2f}" for c in candidates)
            print(f"  [ALL-3D] '{object_name}' -> winner={win['label']} ({summary})", flush=True)
            return out_obj_path, f"{win['label']} ({summary})"

    if plugin_mode == "compare":
        import shutil
        from opsis.mesh_qa import audit_reconstructed_object_3d
        from opsis.gemini_3d_builder import generate_3d_cad_with_gemini

        base_no_ext = out_obj_path[:-4] if out_obj_path.lower().endswith(".obj") else out_obj_path
        hy_path = f"{base_no_ext}_hunyuan3d.obj"
        gm_path = f"{base_no_ext}_gemini3d.obj"

        hy_built, hy_backend = reconstruct_object_3d_multiview(
            valid, target_dims_mm, hy_path, object_name=object_name, plugin_mode="hunyuan3d", allow_silhouette_fallback=False
        )
        gm_built = generate_3d_cad_with_gemini(
            object_name=object_name or "Rigid Object",
            target_dims_mm=target_dims_mm,
            out_obj_path=gm_path,
            crops_rgba=valid,
            max_faces=16000,
        )
        hy_score = audit_reconstructed_object_3d(hy_built, target_dims_mm, reference_crop_rgba=valid[0])["filter_score"] if (hy_built and os.path.isfile(hy_built)) else -1.0
        gm_score = audit_reconstructed_object_3d(gm_built, target_dims_mm, reference_crop_rgba=valid[0])["filter_score"] if (gm_built and os.path.isfile(gm_built)) else -1.0
        print(f"  [COMPARE 3D] '{object_name}': Hunyuan3D QA={hy_score:.3f} vs Gemini3D QA={gm_score:.3f}", flush=True)

        # Prefer Hunyuan3D on organic/complex objects unless Gemini3D clearly wins by >= 0.15 (or object is prismatic/box)
        is_prismatic = _prefers_procedural_cad(object_name)
        pick_hy = bool(
            hy_built and os.path.isfile(hy_built)
            and (hy_score >= gm_score if is_prismatic else (hy_score >= 0.55 and (gm_score - hy_score) < 0.15))
        )
        winner_path, winner_tag = (
            (hy_built, f"compare_winner:{hy_backend}(hy={hy_score:.2f}_vs_gm={gm_score:.2f})")
            if pick_hy
            else (gm_built, f"compare_winner:gemini3d_cad(gm={gm_score:.2f}_vs_hy={hy_score:.2f})")
        )
        if winner_path and os.path.isfile(winner_path):
            shutil.copy2(winner_path, out_obj_path)
            w_mtl = winner_path[:-4] + ".mtl"
            if os.path.isfile(w_mtl):
                shutil.copy2(w_mtl, out_obj_path[:-4] + ".mtl")
            return out_obj_path, winner_tag
        # Fall through to silhouette fallback if both failed

    if plugin_mode == "gemini3d" or (plugin_mode == "hybrid" and _prefers_procedural_cad(object_name)):
        from opsis.gemini_3d_builder import generate_3d_cad_with_gemini
        g_res = generate_3d_cad_with_gemini(
            object_name=object_name or "Rigid Object",
            target_dims_mm=target_dims_mm,
            out_obj_path=out_obj_path,
            crops_rgba=valid,
            max_faces=16000,
        )
        if g_res is not None:
            return g_res, ("hybrid_gemini3d_cad" if plugin_mode == "hybrid" else "level2_gemini3d_cad")

    eff_mode = "hunyuan3d" if plugin_mode == "hybrid" else plugin_mode
    if len(valid) >= 2 and eff_mode in ("hunyuan3d", "auto"):
        mv_res = _try_hunyuan3d_mv_gpu(valid, target_dims_mm, out_obj_path)
        if mv_res is not None:
            return mv_res, "level2_hunyuan3d_2mv"

    best = _select_cleanest_crop_for_3d(valid)
    bgr = cv2.cvtColor(best[:, :, :3], cv2.COLOR_RGB2BGR)
    mask = (best[:, :, 3] > 127).astype(np.uint8) * 255 if best.shape[2] == 4 else np.full(bgr.shape[:2], 255, dtype=np.uint8)
    built, backend = reconstruct_object_3d_with_plugins(
        bgr_frame=bgr,
        obj_mask=mask,
        target_dims_mm=target_dims_mm,
        out_obj_path=out_obj_path,
        object_name=object_name,
        plugin_mode=eff_mode,
    )
    if built is not None:
        return built, backend

    # Smart Gemini Procedural 3D CAD fallback before flat silhouette relief
    if object_name:
        try:
            from opsis.gemini_3d_builder import generate_3d_cad_with_gemini
            g_res = generate_3d_cad_with_gemini(
                object_name=object_name,
                target_dims_mm=target_dims_mm,
                out_obj_path=out_obj_path,
                crops_rgba=valid,
                max_faces=16000,
            )
            if g_res is not None:
                return g_res, "level2_gemini3d_cad_fallback"
        except Exception:
            pass

    if allow_silhouette_fallback:
        try:
            from opsis.object_mesh_3d_gen import build_sculpted_textured_obj

            sil_path = build_sculpted_textured_obj(
                bgr_frame=bgr,
                obj_mask=mask,
                target_dims_mm=target_dims_mm,
                out_obj_path=out_obj_path,
                object_name=object_name,
                use_generative_3d=False,
            )
            if sil_path and os.path.isfile(sil_path):
                return sil_path, "tier2_sculpted_silhouette"
        except Exception as e:
            print(f"  [!] Tier-2 silhouette fallback failed ({e})", flush=True)

    return None, "failed"
