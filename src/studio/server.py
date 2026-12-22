"""
FastAPI Backend Server for Opsis Studio (`src/studio/server.py`).

Autonomous Video-to-3D-Object inspection & export API:
- Serves YouTube / local video clips, 0-cut shot metadata, and extracted 3D objects.
- Supports optional `has_hands` mode (enables hand-ruler metric calibration & skin masking;
  when disabled, runs pure object-centric camera-motion / VLM scale estimation).
- Exports clean per-clip and all-objects `.zip` bundles (`.obj` + `.mtl` + `.png` + `objects.json`).
"""

import asyncio
import glob
import io
import json
import os
import sys
import zipfile
from typing import Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(
    title="Opsis Studio API",
    description="Monocular Video-to-3D Object Discovery, Multi-Cut Re-ID & Metric Reconstruction",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(REPO_ROOT, "src", "studio", "static")
DATA_CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
DATA_PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
DATA_MODELS_DIR = os.path.join(REPO_ROOT, "data", "models")

for _d in (STATIC_DIR, DATA_CLIPS_DIR, DATA_PROCESSED_DIR, DATA_MODELS_DIR):
    os.makedirs(_d, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/data/processed", StaticFiles(directory=DATA_PROCESSED_DIR), name="processed")
app.mount("/data/models", StaticFiles(directory=DATA_MODELS_DIR), name="models")

_TRAJ_META_CACHE: Dict[str, tuple] = {}
_DISK_CACHE_PATH = os.path.join(DATA_PROCESSED_DIR, ".studio_meta_cache.json")
_DISK_CACHE_LOADED = False


def _load_disk_meta_cache() -> None:
    global _DISK_CACHE_LOADED
    if _DISK_CACHE_LOADED:
        return
    _DISK_CACHE_LOADED = True
    try:
        if os.path.isfile(_DISK_CACHE_PATH):
            with open(_DISK_CACHE_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], list) and len(v[0]) == 2:
                        _TRAJ_META_CACHE[k] = ((int(v[0][0]), int(v[0][1])), v[1])
    except Exception:
        pass


def _save_disk_meta_cache() -> None:
    try:
        payload = {k: [[sig[0], sig[1]], val] for k, (sig, val) in _TRAJ_META_CACHE.items()}
        tmp_path = _DISK_CACHE_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp_path, _DISK_CACHE_PATH)
    except Exception:
        pass


def _semantic_object_family_fast(label: str) -> str:
    """Pure-Python semantic family normalizer (avoids importing heavy ML packages in the web server)."""
    q = (label or "").lower().strip()
    if any(w in q for w in ("box", "carton", "package", "packaging", "presentation box", "gift box")):
        return "box_container"
    if any(w in q for w in ("padlock", "loto", "shackle")):
        return "padlock"
    if any(w in q for w in ("cylinder", "lock core", "plug", "housing", "bible")):
        return "lock_cylinder"
    if any(w in q for w in ("swiss army", "pocket knife", "alox", "folding knife", "blade")):
        return "pocket_knife"
    if any(w in q for w in ("spray", "wd-40", "wd40", "aerosol", "can")):
        return "spray_can"
    if any(w in q for w in ("key", "pick", "tension", "wrench")):
        return "key_or_pick"
    if any(w in q for w in ("cube", "rubik", "speedcube")):
        return "speedcube"
    if any(w in q for w in ("controller", "dualsense", "gamepad")):
        return "controller"
    tokens = [t for t in q.replace("-", " ").split() if len(t) > 2]
    return "_".join(tokens[:2]) if tokens else q


def _deduplicate_scene_objects(raw_objs: List[Dict]) -> List[Dict]:
    """
    Merges duplicate detections of the same physical object family (e.g. multiple
    Florence-2/Gemini guesses for the same box or knife) while preserving the
    reconstructed 3D mesh (`obj_url`) and unioning appearance frame intervals.
    """
    merged: List[Dict] = []
    by_family: Dict[str, Dict] = {}
    for o in (raw_objs or []):
        if not isinstance(o, dict):
            continue
        name = str(o.get("name") or o.get("object_id") or "").strip()
        fam = _semantic_object_family_fast(name)
        has_mesh = bool(o.get("obj_url"))
        if fam in by_family:
            existing = by_family[fam]
            # Prefer the entry that has a reconstructed 3D .obj mesh
            if has_mesh and not existing.get("obj_url"):
                existing["obj_url"] = o.get("obj_url")
                existing["name"] = name or existing.get("name")
                if o.get("mesh_solver"):
                    existing["mesh_solver"] = o.get("mesh_solver")
            # Union visibility frame & time ranges
            fa_old, fd_old = existing.get("frame_appear"), existing.get("frame_disappear")
            fa_new, fd_new = o.get("frame_appear"), o.get("frame_disappear")
            if fa_new is not None:
                existing["frame_appear"] = int(min(fa_old, fa_new)) if fa_old is not None else int(fa_new)
            if fd_new is not None:
                existing["frame_disappear"] = int(max(fd_old, fd_new)) if fd_old is not None else int(fd_new)
            ta_old, td_old = existing.get("t_appear_sec"), existing.get("t_disappear_sec")
            ta_new, td_new = o.get("t_appear_sec"), o.get("t_disappear_sec")
            if ta_new is not None:
                existing["t_appear_sec"] = round(float(min(ta_old, ta_new)) if ta_old is not None else float(ta_new), 2)
            if td_new is not None:
                existing["t_disappear_sec"] = round(float(max(td_old, td_new)) if td_old is not None else float(td_new), 2)
            if o.get("trajectory_6dof") and not existing.get("trajectory_6dof"):
                existing["trajectory_6dof"] = o.get("trajectory_6dof")
            continue
        rec = dict(o)
        merged.append(rec)
        by_family[fam] = rec
    return merged


def _get_traj_meta(traj_file: str) -> Optional[Dict]:
    _load_disk_meta_cache()
    try:
        st = os.stat(traj_file)
        sig = (st.st_mtime_ns, st.st_size)
        cache_key = os.path.basename(traj_file)
        cached = _TRAJ_META_CACHE.get(cache_key)
        if cached and cached[0] == sig:
            return cached[1]
        with open(traj_file, "r", encoding="utf-8") as f:
            t = json.load(f)
        dedup_objs = _deduplicate_scene_objects(t.get("scene_objects") or [])
        summary = {
            "workpiece_name": t.get("workpiece_name"),
            "workpiece_dims_mm": t.get("workpiece_dims_mm"),
            "workpiece_physics": t.get("workpiece_physics"),
            "camera_intrinsics": t.get("camera_intrinsics"),
            "camera_three": t.get("camera_three"),
            "input_validation": t.get("input_validation"),
            "yield_audit": t.get("yield_audit"),
            "visual_object_id": t.get("visual_object_id"),
            "physical_spec": t.get("physical_spec"),
            "has_hands": t.get("has_hands", True),
            "scene_objects": [
                {k: v for k, v in o.items() if k != "trajectory_6dof"}
                for o in dedup_objs
            ],
        }
        _TRAJ_META_CACHE[cache_key] = (sig, summary)
        _save_disk_meta_cache()
        return summary
    except Exception:
        return None


def load_clips(include_rejected: bool = False) -> List[Dict]:
    clips: List[Dict] = []
    for meta_path in sorted(glob.glob(os.path.join(DATA_CLIPS_DIR, "*.json"))):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue
        clip_id = meta.get("id") or meta.get("clip_id")
        if not clip_id:
            continue
        video_url = meta.get("video_url") or f"/data/clips/{clip_id}.mp4"
        video_file = os.path.join(REPO_ROOT, video_url.lstrip("/"))
        traj_file = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
        if not (os.path.isfile(video_file) and os.path.isfile(traj_file)):
            continue

        tdata = _get_traj_meta(traj_file) or {}
        in_val = meta.get("input_validation") or tdata.get("input_validation")
        out_val = meta.get("yield_audit") or tdata.get("yield_audit")
        scene_objs = tdata.get("scene_objects") or []
        wp_name = tdata.get("workpiece_name") or meta.get("workpiece", clip_id)
        # Prefer trajectory's own obj_url / scene_objects obj_url so stale disk meshes don't mask failed runs
        has_traj_mesh = any(bool(o.get("obj_url")) for o in scene_objs)
        wp_obj = f"{clip_id}_workpiece.obj"
        disk_obj = f"/data/models/{wp_obj}" if os.path.isfile(os.path.join(DATA_MODELS_DIR, wp_obj)) else ""
        obj_url = meta.get("obj_url") or (disk_obj if (has_traj_mesh or not scene_objs) else "")

        # Opsis 3D Auto-QA Quarantine rules with explicit human-readable reasons
        quarantine_reasons: List[str] = []
        if not obj_url and not has_traj_mesh:
            quarantine_reasons.append("No 3D object mesh reconstructed for this scene.")
        if str(wp_name or "").strip().lower() in ("unknown object", "unknown", "none", ""):
            quarantine_reasons.append("Primary object could not be identified (VLM returned 'unknown object').")
        if isinstance(out_val, dict):
            qa_status = str(out_val.get("status", "")).upper()
            qa_score = out_val.get("filter_score")
            if qa_status == "REJECTED":
                quarantine_reasons.append(f"3D Auto-QA rejected (score={qa_score}).")
            elif qa_status == "REVIEW" and isinstance(qa_score, (int, float)) and float(qa_score) < 0.50:
                quarantine_reasons.append(f"Low 3D Auto-QA quality score ({float(qa_score):.2f} < 0.50).")
            for rr in (out_val.get("rejection_reasons") or []):
                if str(rr) not in quarantine_reasons:
                    quarantine_reasons.append(str(rr))

        is_rejected = len(quarantine_reasons) > 0
        if not include_rejected and is_rejected:
            continue
        dur_sec = float(meta.get("duration_sec", 10.0))
        fps_val = float(meta.get("fps", 30.0))
        shot_lbl = clip_id.split("_shot")[-1].split("_")[0] if "_shot" in clip_id else "1"
        src_url = meta.get("source_url", "")
        if not src_url and clip_id.startswith("yt_") and "_shot" in clip_id:
            vid_id = clip_id[3:].split("_shot")[0]
            if len(vid_id) >= 8:
                src_url = f"https://www.youtube.com/watch?v={vid_id}"

        clips.append({
            "id": clip_id,
            "title": f"{wp_name} — Shot {shot_lbl} ({int(round(dur_sec))}s)",
            "parent_video": meta.get("parent_video") or os.path.basename(video_file),
            "source_url": src_url,
            "video_url": video_url,
            "obj_url": obj_url,
            "duration_sec": dur_sec,
            "fps": fps_val,
            "total_frames": int(meta.get("total_frames") or max(1, round(dur_sec * fps_val))),
            "workpiece": wp_name,
            "has_hands": bool(tdata.get("has_hands", True)),
            "camera_intrinsics": tdata.get("camera_intrinsics"),
            "camera_three": tdata.get("camera_three"),
            "quality_gate_status": "REJECTED" if is_rejected else "CERTIFIED",
            "quarantine_reasons": quarantine_reasons,
            "input_validation": in_val,
            "output_validation": out_val,
            "visual_object_id": tdata.get("visual_object_id"),
            "physical_spec": tdata.get("physical_spec"),
            "scene_objects": scene_objs,
        })
    return clips


@app.get("/")
async def index():
    return FileResponse(
        os.path.join(STATIC_DIR, "index.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
    )


@app.get("/data/clips/{filename}")
async def stream_clip_video(filename: str, request: Request):
    file_path = os.path.join(DATA_CLIPS_DIR, filename)
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Clip not found")
    file_size = os.path.getsize(file_path)
    range_header = request.headers.get("range")
    if not range_header:
        def full_iter():
            with open(file_path, "rb") as f:
                while chunk := f.read(65536):
                    yield chunk
        return StreamingResponse(full_iter(), media_type="video/mp4", headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)})
    parts = range_header.strip().replace("bytes=", "").split("-")
    start = max(0, int(parts[0])) if parts[0] else 0
    end = min(file_size - 1, int(parts[1])) if len(parts) > 1 and parts[1] else file_size - 1
    length = (end - start) + 1

    def range_iter():
        with open(file_path, "rb") as f:
            f.seek(start)
            rem = length
            while rem > 0:
                chunk = f.read(min(65536, rem))
                if not chunk:
                    break
                rem -= len(chunk)
                yield chunk

    return StreamingResponse(
        range_iter(),
        status_code=206,
        media_type="video/mp4",
        headers={"Content-Range": f"bytes {start}-{end}/{file_size}", "Accept-Ranges": "bytes", "Content-Length": str(length)},
    )


@app.get("/api/clips")
async def api_clips():
    return load_clips(include_rejected=False)


@app.get("/api/clips/rejected")
async def api_clips_rejected():
    return [c for c in load_clips(include_rejected=True) if c["quality_gate_status"] != "CERTIFIED"]


@app.get("/api/clip/{clip_id}/trajectory")
async def api_clip_trajectory(clip_id: str):
    path = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Trajectory not found")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data.get("scene_objects"), list):
        dedup = _deduplicate_scene_objects(data["scene_objects"])
        label_map = {
            "hunyuan3d": "Hunyuan3D-2mini",
            "sf3d": "TripoSR / SF3D",
            "triposg": "TripoSG",
            "trellis": "TRELLIS",
            "instantmesh": "InstantMesh (EasyHOI)",
            "gemini3d": "Gemini 3D CAD",
            "silhouette": "Sculpted Silhouette",
        }
        for o in dedup:
            obj_url = o.get("obj_url") or ""
            if obj_url.lower().endswith(".obj"):
                base_rel = obj_url[:-4]
                variants = {}
                scored_by_id = {
                    str(v.get("id")): dict(v)
                    for v in (o.get("mesh_variants_scored") or [])
                    if isinstance(v, dict) and v.get("id")
                }
                for tag in ("hunyuan3d", "sf3d", "triposg", "trellis", "instantmesh", "gemini3d", "silhouette"):
                    cand_rel = f"{base_rel}_{tag}.obj"
                    if os.path.isfile(os.path.join(REPO_ROOT, cand_rel.lstrip("/"))):
                        variants[tag] = cand_rel
                        if tag not in scored_by_id:
                            scored_by_id[tag] = {
                                "id": tag,
                                "label": label_map.get(tag, tag),
                                "url": cand_rel,
                                "score": None,
                            }
                if variants:
                    o["mesh_variants"] = variants
                    scored_list = list(scored_by_id.values())
                    # Keep best-scored first (None scores at end, preferring hunyuan3d over gemini3d on tie)
                    scored_list.sort(
                        key=lambda x: (
                            x.get("score") is not None,
                            float(x.get("score") or 0.0),
                            1 if x.get("id") == "hunyuan3d" else 0,
                        ),
                        reverse=True,
                    )
                    o["mesh_variants_scored"] = scored_list
        data["scene_objects"] = dedup
    return JSONResponse(content=data)


def _write_clip_folder_to_zip(zf: zipfile.ZipFile, clip_id: str) -> Dict:
    """
    Writes one shot's complete 3D assets and metadata into its own `<clip_id>/`
    subfolder inside `zf`:
      - `<clip_id>/models/*.obj/.mtl/.png`
      - `<clip_id>/scene_metadata.json` (camera optics, scene info, deduplicated objects)
      - `<clip_id>/<clip_id>_trajectory.json`
    """
    folder = clip_id
    model_files = []
    for pat in (f"{clip_id}_workpiece*", f"{clip_id}_obj*"):
        for fp in sorted(glob.glob(os.path.join(DATA_MODELS_DIR, pat))):
            if os.path.isfile(fp):
                bn = os.path.basename(fp)
                if bn not in model_files:
                    model_files.append(bn)
                    zf.write(fp, f"{folder}/models/{bn}")

    meta_p = os.path.join(DATA_CLIPS_DIR, f"{clip_id}.json")
    clip_meta = {}
    if os.path.isfile(meta_p):
        try:
            with open(meta_p, "r", encoding="utf-8") as f:
                clip_meta = json.load(f)
        except Exception:
            clip_meta = {}

    traj_p = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
    traj_data = {}
    if os.path.isfile(traj_p):
        try:
            with open(traj_p, "r", encoding="utf-8") as f:
                traj_data = json.load(f)
        except Exception:
            traj_data = {}

    dedup_objs = _deduplicate_scene_objects(traj_data.get("scene_objects") or [])
    src_url = clip_meta.get("source_url") or traj_data.get("youtube_url") or ""
    if not src_url and clip_id.startswith("yt_") and "_shot" in clip_id:
        vid_id = clip_id[3:].split("_shot")[0]
        if len(vid_id) >= 8:
            src_url = f"https://www.youtube.com/watch?v={vid_id}"

    scene_metadata = {
        "clip_id": clip_id,
        "parent_video": clip_meta.get("parent_video") or f"{clip_id}.mp4",
        "youtube_url": src_url,
        "duration_sec": clip_meta.get("duration_sec"),
        "fps": clip_meta.get("fps") or traj_data.get("fps"),
        "total_frames": clip_meta.get("total_frames"),
        "has_hands": traj_data.get("has_hands", clip_meta.get("has_hands", True)),
        "camera_intrinsics": traj_data.get("camera_intrinsics"),
        "camera_three": traj_data.get("camera_three"),
        "workpiece_name": traj_data.get("workpiece_name") or clip_meta.get("workpiece"),
        "workpiece_dims_mm": traj_data.get("workpiece_dims_mm"),
        "workpiece_physics": traj_data.get("workpiece_physics"),
        "visual_object_id": traj_data.get("visual_object_id"),
        "physical_spec": traj_data.get("physical_spec"),
        "sota_bricks_used": traj_data.get("sota_bricks_used"),
        "scale_graph_audit": traj_data.get("scale_graph_audit"),
        "yield_audit": traj_data.get("yield_audit") or clip_meta.get("yield_audit"),
        "models": [f"models/{m}" for m in model_files],
        "scene_objects": [{k: v for k, v in o.items() if k != "trajectory_6dof"} for o in dedup_objs],
    }
    zf.writestr(f"{folder}/scene_metadata.json", json.dumps(scene_metadata, indent=2))
    if traj_data:
        traj_clean = dict(traj_data)
        traj_clean["scene_objects"] = dedup_objs
        zf.writestr(f"{folder}/{clip_id}_trajectory.json", json.dumps(traj_clean))
    return {"clip_id": clip_id, "youtube_url": src_url, "num_objects": len(dedup_objs), "num_model_files": len(model_files)}


@app.get("/api/clip/{clip_id}/export-zip")
async def api_export_clip_zip(clip_id: str):
    """Exports all reconstructed 3D object meshes (.obj/.mtl/.png) + scene/camera metadata inside `<clip_id>/`."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        _write_clip_folder_to_zip(zf, clip_id)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="opsis_{clip_id}_3d_objects.zip"'},
    )


@app.get("/api/export-all-zip")
async def api_export_all_zip():
    """Exports ALL scenes into one structured .zip with a dedicated `<clip_id>/` subfolder per video/shot."""
    clips = load_clips(include_rejected=False)
    buf = io.BytesIO()
    manifest_entries = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for c in clips:
            manifest_entries.append(_write_clip_folder_to_zip(zf, c["id"]))
        zf.writestr("manifest.json", json.dumps({"engine": "Opsis", "num_scenes": len(manifest_entries), "scenes": manifest_entries}, indent=2))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="opsis_all_scenes_3d_objects.zip"'},
    )


class ExtractRequest(BaseModel):
    clip_id: str
    has_hands: bool = True


@app.post("/api/opsis/discover")
async def api_discover_objects(req: ExtractRequest):
    """Runs Opsis Stage 1-2 multi-object discovery & multi-angle crop harvesting on a clip."""
    mp4_path = os.path.join(DATA_CLIPS_DIR, f"{req.clip_id}.mp4")
    if not os.path.isfile(mp4_path):
        raise HTTPException(status_code=404, detail=f"Clip MP4 not found: {req.clip_id}")
    from src.pose_extraction.object_solver import discover_scene_object_tracks
    rh_2d, lh_2d = None, None
    if req.has_hands:
        traj_p = os.path.join(DATA_PROCESSED_DIR, f"{req.clip_id}_trajectory.json")
        if os.path.isfile(traj_p):
            with open(traj_p, "r", encoding="utf-8") as f:
                t = json.load(f)
            rh_2d = [fr.get("rh_2d") for fr in t.get("frames", [])]
            lh_2d = [fr.get("lh_2d") for fr in t.get("frames", [])]
    tracks = discover_scene_object_tracks(mp4_path, rh_2d_seq=rh_2d, lh_2d_seq=lh_2d, sample_interval_sec=1.0, max_objects=6)
    return {
        "clip_id": req.clip_id,
        "has_hands": req.has_hands,
        "tracks": [
            {
                "track_id": tr.track_id,
                "label": tr.label,
                "is_manipulated": tr.is_manipulated,
                "held_by": tr.held_by if req.has_hands else "SCENE",
                "frame_appear": tr.frame_appear,
                "frame_disappear": tr.frame_disappear,
                "t_appear_sec": tr.t_appear_sec,
                "t_disappear_sec": tr.t_disappear_sec,
                "motion_energy": tr.motion_energy,
                "harvested_views": len(tr.harvested_views),
            }
            for tr in tracks
        ],
    }


# ── Phase 8: Cross-Video Canonical 3D Object Library API (Opsis Studio & Praxis) ──

@app.get("/api/library")
async def api_library_list(q: str = "", family: str = ""):
    """Lists all canonical 3D objects in the cross-video Object Library (auto-syncs if empty)."""
    from opsis.object_library import CanonicalObjectLibrary

    lib = CanonicalObjectLibrary()
    if not lib.objects:
        lib.sync_from_processed(DATA_PROCESSED_DIR, DATA_MODELS_DIR)
    items = lib.search(query=q, family=family)
    families = sorted({(e.get("semantic_family") or "rigid_object") for e in lib.objects.values()})
    return {
        "count": len(items),
        "total_canonical": len(lib.objects),
        "total_videos": len(lib.videos),
        "families": families,
        "praxis_lookup_endpoint": "/api/library/lookup?q=<object_name>",
        "objects": items,
    }


@app.get("/api/library/lookup")
async def api_library_lookup(q: str):
    """Canonical object lookup endpoint for Praxis or external robotics/3D consumers."""
    from opsis.object_library import CanonicalObjectLibrary

    lib = CanonicalObjectLibrary()
    if not lib.objects:
        lib.sync_from_processed(DATA_PROCESSED_DIR, DATA_MODELS_DIR)
    match = lib.lookup_object(q)
    return {
        "query": q,
        "found": match is not None,
        "object": match,
        "export_zip_url": f"/api/library/export/{match['object_key']}.zip" if match else None,
    }


@app.post("/api/library/sync")
async def api_library_sync():
    """Rescans all processed clips and updates the canonical 3D Object Library."""
    from opsis.object_library import CanonicalObjectLibrary

    lib = CanonicalObjectLibrary()
    stats = lib.sync_from_processed(DATA_PROCESSED_DIR, DATA_MODELS_DIR)
    return {"status": "ok", **stats}


@app.get("/api/library/assets/{object_key}/{filename}")
async def api_library_asset(object_key: str, filename: str):
    """Serves canonical `.obj`, `.mtl`, `.png`, or `_collision.obj` files from the Object Library."""
    from opsis.object_library import DEFAULT_LIBRARY_DIR

    safe_key = os.path.basename(object_key)
    safe_fn = os.path.basename(filename)
    path = os.path.join(DEFAULT_LIBRARY_DIR, "assets", safe_key, safe_fn)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Library asset not found: {safe_key}/{safe_fn}")
    return FileResponse(path)


@app.get("/api/library/export/{object_key}.zip")
async def api_library_export_zip(object_key: str):
    """Exports a self-contained Praxis-ready `.zip` pack for a single canonical 3D object."""
    from opsis.object_library import CanonicalObjectLibrary

    lib = CanonicalObjectLibrary()
    res = lib.export_object_zip_bytes(os.path.basename(object_key))
    if not res:
        raise HTTPException(status_code=404, detail=f"Object not found in library: {object_key}")
    fname, payload = res
    return StreamingResponse(
        io.BytesIO(payload),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
