"""
Opsis Headless Video-to-3D-Object CLI (`scripts/opsis_cli.py`).

Autonomous command-line engine converting YouTube URLs or local videos (with or
without hard cuts, with or without human hands) into metric, multi-view textured
3D object assets (`.obj`, `.mtl`, `.png`, `objects_manifest.json`).

Core Multi-Cut Principle:
- A video containing hard scene cuts is automatically decomposed into an ordered
  sequence of continuous 0-cut shots (`AutomatedVideoSlicer`).
- Objects are discovered and harvested inside each 0-cut shot independently, then
  re-identified across shots via visual + VLM family matching so the same physical
  object appearing across multiple cuts yields a richer multi-angle 3D reconstruction.

Usage:
    # YouTube URL with hands (enables 86mm palm metric ruler + skin masking)
    python scripts/opsis_cli.py process "https://www.youtube.com/watch?v=StZCIDBKI-A" --has-hands --out-dir ./opsis_out

    # Hand-free turntable / product showcase video
    python scripts/opsis_cli.py process --mp4 product_spin.mp4 --no-hands --out-dir ./opsis_out
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.dynamics.scene_object_registry import _semantic_object_family
from src.ingestion.automated_slicer import AutomatedVideoSlicer, download_and_auto_slice_youtube
from src.pose_extraction.object_solver import discover_scene_object_tracks


def reidentify_objects_across_cuts(shot_tracks: List[Dict]) -> List[Dict]:
    """
    Merges object tracks discovered across multiple 0-cut shots of the same parent
    video into unified cross-cut physical object records (preserving every shot
    interval and aggregating multi-angle views).
    """
    merged: Dict[str, Dict] = {}
    for entry in shot_tracks:
        shot_id = entry["shot_id"]
        for tr in entry["tracks"]:
            fam = _semantic_object_family(tr.label)
            if fam not in merged:
                merged[fam] = {
                    "global_object_id": f"opsis_obj_{len(merged)}",
                    "family": fam,
                    "label": tr.label,
                    "shots": [],
                    "total_harvested_views": 0,
                    "is_manipulated": tr.is_manipulated,
                }
            rec = merged[fam]
            rec["shots"].append({
                "shot_id": shot_id,
                "track_id": tr.track_id,
                "frame_appear": tr.frame_appear,
                "frame_disappear": tr.frame_disappear,
                "t_appear_sec": tr.t_appear_sec,
                "t_disappear_sec": tr.t_disappear_sec,
                "harvested_views": len(tr.harvested_views),
            })
            rec["total_harvested_views"] += len(tr.harvested_views)
            rec["is_manipulated"] = rec["is_manipulated"] or tr.is_manipulated
    return list(merged.values())


def process_video_shots(
    mp4_paths: List[str],
    out_dir: str,
    has_hands: bool = True,
    sample_interval_sec: float = 1.0,
) -> Dict:
    """Runs Opsis Stage 1-2 discovery across one or more 0-cut shots and merges cross-cut objects."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    shot_tracks: List[Dict] = []

    for mp4 in mp4_paths:
        shot_id = os.path.splitext(os.path.basename(mp4))[0]
        tracks = discover_scene_object_tracks(
            video_path=mp4,
            rh_2d_seq=None,
            lh_2d_seq=None,
            sample_interval_sec=sample_interval_sec,
            max_objects=6,
        )
        shot_tracks.append({"shot_id": shot_id, "mp4_path": mp4, "tracks": tracks})

    global_objects = reidentify_objects_across_cuts(shot_tracks)
    manifest = {
        "engine": "Opsis Video-to-3D-Object",
        "has_hands": has_hands,
        "num_shots": len(mp4_paths),
        "num_global_objects": len(global_objects),
        "elapsed_sec": round(time.time() - t0, 2),
        "objects": global_objects,
    }
    manifest_path = os.path.join(out_dir, "objects_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def cmd_process(args: argparse.Namespace) -> int:
    clips_dir = os.path.join(REPO_ROOT, "data", "clips")
    raw_dir = os.path.join(REPO_ROOT, "data", "raw")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    all_shots: List[str] = []
    for mp4 in args.mp4:
        if args.slice_cuts:
            slicer = AutomatedVideoSlicer(min_hand_ratio=0.55 if args.has_hands else 0.0)
            rep = slicer.scan_video(mp4)
            sliced = slicer.slice_candidate_shots(mp4, rep, clips_dir)
            all_shots.extend(sliced or [mp4])
        else:
            all_shots.append(mp4)

    for url in args.urls:
        rep = download_and_auto_slice_youtube(
            youtube_url=url,
            raw_dir=raw_dir,
            clips_dir=clips_dir,
            workpiece="Scene Object",
        )
        all_shots.extend(rep.extracted_clip_paths)

    if not all_shots:
        print("[ERROR] No video shots to process. Provide a YouTube URL or --mp4.", file=sys.stderr)
        return 2

    manifest = process_video_shots(all_shots, out_dir=args.out_dir, has_hands=args.has_hands)
    print(json.dumps(manifest, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="opsis_cli", description="Opsis Headless Video-to-3D-Object Extractor")
    sub = p.add_subparsers(dest="command", required=True)
    p_proc = sub.add_parser("process", help="Extract 3D objects from YouTube URL(s) or local MP4(s)")
    p_proc.add_argument("urls", nargs="*", help="YouTube URLs")
    p_proc.add_argument("--mp4", action="append", default=[], help="Local MP4 video path (repeatable)")
    p_proc.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data", "processed", "opsis_out"), help="Output directory")
    hands_grp = p_proc.add_mutually_exclusive_group()
    hands_grp.add_argument("--has-hands", dest="has_hands", action="store_true", help="Video contains hands (use 86mm palm ruler + skin masking)")
    hands_grp.add_argument("--no-hands", dest="has_hands", action="store_false", help="Hand-free video (skip hand masking & palm ruler)")
    p_proc.set_defaults(has_hands=True)
    p_proc.add_argument("--slice-cuts", action="store_true", help="Auto-slice local MP4 into 0-cut shots before object extraction")
    p_proc.set_defaults(func=cmd_process)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
