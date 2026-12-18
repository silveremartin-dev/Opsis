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


def _get_traj_meta(traj_file: str) -> Optional[Dict]:
    try:
        st = os.stat(traj_file)
        sig = (st.st_mtime_ns, st.st_size)
        cached = _TRAJ_META_CACHE.get(traj_file)
        if cached and cached[0] == sig:
            return cached[1]
        with open(traj_file, "r", encoding="utf-8") as f:
            t = json.load(f)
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
                for o in (t.get("scene_objects") or [])
            ],
        }
        _TRAJ_META_CACHE[traj_file] = (sig, summary)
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
        is_rejected = (
            (isinstance(in_val, dict) and in_val.get("passed") is False)
            or (isinstance(out_val, dict) and out_val.get("status") == "REJECTED")
        )
        if not include_rejected and is_rejected:
            continue

        wp_obj = f"{clip_id}_workpiece.obj"
        obj_url = f"/data/models/{wp_obj}" if os.path.isfile(os.path.join(DATA_MODELS_DIR, wp_obj)) else meta.get("obj_url", "")
        dur_sec = float(meta.get("duration_sec", 10.0))
        fps_val = float(meta.get("fps", 30.0))
        wp_name = tdata.get("workpiece_name") or meta.get("workpiece", clip_id)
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
            "input_validation": in_val,
            "output_validation": out_val,
            "visual_object_id": tdata.get("visual_object_id"),
            "physical_spec": tdata.get("physical_spec"),
            "scene_objects": tdata.get("scene_objects") or [],
        })
    return clips


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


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
        return JSONResponse(content=json.load(f))


@app.get("/api/clip/{clip_id}/export-zip")
async def api_export_clip_zip(clip_id: str):
    """Exports all reconstructed 3D object meshes (.obj/.mtl/.png) + metadata for a clip as a .zip."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for pat in (f"{clip_id}_workpiece*", f"{clip_id}_obj*"):
            for fp in sorted(glob.glob(os.path.join(DATA_MODELS_DIR, pat))):
                if os.path.isfile(fp):
                    zf.write(fp, os.path.join("models", os.path.basename(fp)))
        traj_p = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
        if os.path.isfile(traj_p):
            zf.write(traj_p, f"{clip_id}_objects.json")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="opsis_{clip_id}_3d_objects.zip"'},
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
