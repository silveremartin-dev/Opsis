"""
Opsis Phase 8: Cross-Video Canonical 3D Object Library & 3-Branch New-Video Intake.

Maintains a persistent, video-agnostic canonical catalog (`data/object_library/catalog.json`)
of reconstructed 3D objects indexed by normalized brand/model identity, semantic family,
metric dimensions, and source video provenance.

Supports the 3-branch new-video intake workflow for Opsis and Praxis:
  1. Known video   -> return linked canonical assets & trajectories immediately.
  2. Known object  -> retrieve canonical 3D mesh from catalog without GPU regeneration,
                      link the new video as an additional source, and export `bbox_2d`.
  3. Unknown object -> reconstruct 3D mesh, register into catalog, or upgrade existing
                       canonical mesh when `--force-reconstruct` yields a higher QA score.
"""

from __future__ import annotations

import datetime as _dt
import io
import json
import os
import re
import shutil
import zipfile
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_LIBRARY_DIR = os.path.join(REPO_ROOT, "data", "object_library")

_STOPWORDS = frozenset({
    "a", "an", "the", "of", "with", "for", "on", "in", "at", "by", "to", "and", "or",
    "side", "left", "right", "top", "bottom", "front", "back", "view", "piece", "item",
    "object", "workpiece", "model",
})


def _tokenize_name(name: str) -> List[str]:
    clean = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()
    return [t for t in clean.split() if t and t not in _STOPWORDS]


def canonical_object_key(name: str) -> str:
    """Produces a deterministic filesystem-safe canonical slug for an object name."""
    toks = _tokenize_name(name)
    if not toks:
        return "unnamed_object"
    return "_".join(toks[:10])


def infer_semantic_family(name: str) -> str:
    """Lightweight, video-agnostic semantic family grouping for catalog browsing & matching."""
    q = (name or "").lower()
    families = [
        ("packaging_box", ("box", "packaging", "carton", "sleeve", "case", "container", "tray")),
        ("padlock_lock", ("padlock", "lock", "cylinder", "latch", "bolt", "hinge", "shackle")),
        ("key_tool", ("key", "wrench", "screwdriver", "tweezers", "spudger", "pick", "bit", "pliers")),
        ("knife_blade", ("knife", "blade", "cutter", "scissors")),
        ("controller_electronics", ("controller", "joystick", "console", "keyboard", "scale", "phone", "tablet")),
        ("coffee_kitchen", ("espresso", "portafilter", "kettle", "grinder", "tamper", "coffee", "milk", "cup", "hopper", "jar", "bottle")),
        ("puzzle_card", ("cube", "card", "manual", "brochure", "book", "bag")),
        ("spray_chemical", ("spray", "cleaner", "can", "cement", "paint")),
    ]
    for fam, kws in families:
        if any(re.search(rf"\b{re.escape(k)}", q) for k in kws):
            return fam
    return "rigid_object"


def _extract_youtube_id(clip_id: str) -> str:
    m = re.match(r"^yt_([A-Za-z0-9_-]{11})_", clip_id or "")
    return m.group(1) if m else ""


def _token_similarity(a_tokens: List[str], b_tokens: List[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    sa, sb = set(a_tokens), set(b_tokens)
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    jaccard = inter / float(len(sa | sb))
    overlap = inter / float(min(len(sa), len(sb)))
    # Require >=2 shared tokens for high overlap boost so 1 generic word never falsely merges
    if inter >= 2:
        return max(jaccard, 0.72 * overlap + 0.28 * jaccard)
    return jaccard


def _dims_compatible(d1: Optional[List[float]], d2: Optional[List[float]], max_ratio: float = 1.55) -> bool:
    if not d1 or not d2 or len(d1) < 3 or len(d2) < 3:
        return True
    s1 = max(float(max(d1)), 1.0)
    s2 = max(float(max(d2)), 1.0)
    ratio = max(s1, s2) / min(s1, s2)
    return ratio <= max_ratio


class CanonicalObjectLibrary:
    """Persistent cross-video catalog of canonical metric 3D objects for Opsis & Praxis."""

    def __init__(self, library_dir: str = DEFAULT_LIBRARY_DIR) -> None:
        self.library_dir = os.path.abspath(library_dir)
        self.assets_dir = os.path.join(self.library_dir, "assets")
        self.catalog_path = os.path.join(self.library_dir, "catalog.json")
        self._data: Dict = {"schema_version": "1.0", "updated_at": "", "objects": {}, "videos": {}}
        self.load()

    def load(self) -> None:
        if os.path.isfile(self.catalog_path):
            try:
                with open(self.catalog_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    self._data["objects"] = raw.get("objects") or {}
                    self._data["videos"] = raw.get("videos") or {}
                    self._data["updated_at"] = raw.get("updated_at") or ""
                    self._data["schema_version"] = raw.get("schema_version") or "1.0"
            except Exception:
                pass

    def save(self) -> None:
        os.makedirs(self.assets_dir, exist_ok=True)
        self._data["updated_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        tmp_p = self.catalog_path + ".tmp"
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)
        os.replace(tmp_p, self.catalog_path)

    @property
    def objects(self) -> Dict[str, Dict]:
        return self._data["objects"]

    @property
    def videos(self) -> Dict[str, List[str]]:
        return self._data["videos"]

    def lookup_video(self, clip_id: str) -> Optional[List[Dict]]:
        """Branch (1): Returns linked canonical object entries if `clip_id` is already indexed."""
        keys = self.videos.get(clip_id)
        if not keys:
            return None
        return [self.objects[k] for k in keys if k in self.objects]

    def lookup_object(
        self,
        name: str,
        dims_mm: Optional[List[float]] = None,
        semantic_family: str = "",
        min_similarity: float = 0.65,
    ) -> Optional[Dict]:
        """
        Branch (2): Finds an existing canonical 3D object matching `name` (exact key, alias,
        or token similarity + semantic family + metric scale agreement).
        """
        if not name or not name.strip():
            return None
        q_key = canonical_object_key(name)
        q_fam = semantic_family or infer_semantic_family(name)
        q_toks = _tokenize_name(name)

        # 1. Exact canonical key match
        if q_key in self.objects:
            entry = self.objects[q_key]
            if _dims_compatible(dims_mm, entry.get("dims_mm")):
                return entry

        # 2. Alias / token similarity match within compatible family & metric scale
        best_entry: Optional[Dict] = None
        best_sim = 0.0
        for entry in self.objects.values():
            e_fam = entry.get("semantic_family") or infer_semantic_family(entry.get("canonical_name", ""))
            if q_fam != "rigid_object" and e_fam != "rigid_object" and q_fam != e_fam:
                continue
            if not _dims_compatible(dims_mm, entry.get("dims_mm")):
                continue
            cand_names = [entry.get("canonical_name", "")] + list(entry.get("aliases") or [])
            sim = max((_token_similarity(q_toks, _tokenize_name(cn)) for cn in cand_names), default=0.0)
            if sim >= min_similarity and sim > best_sim:
                best_sim = sim
                best_entry = entry
        return best_entry

    def get_canonical_mesh_path(self, entry: Dict) -> Optional[str]:
        """Returns the absolute local `.obj` path for a catalog entry if present on disk."""
        rel = entry.get("canonical_obj_rel") or ""
        if not rel:
            return None
        p = os.path.join(self.library_dir, rel)
        return p if os.path.isfile(p) else None

    def copy_canonical_mesh_to(self, entry: Dict, dst_obj_path: str) -> Optional[str]:
        """Copies a canonical object's `.obj`, `.mtl`, `.png`, and optional `_collision.obj` to `dst_obj_path`."""
        src_obj = self.get_canonical_mesh_path(entry)
        if not src_obj:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(dst_obj_path)), exist_ok=True)
        shutil.copy2(src_obj, dst_obj_path)
        src_base = os.path.splitext(src_obj)[0]
        dst_base = os.path.splitext(dst_obj_path)[0]
        for ext in (".mtl", ".png", "_collision.obj"):
            if os.path.isfile(src_base + ext):
                shutil.copy2(src_base + ext, dst_base + ext)
        return dst_obj_path

    def register_object(
        self,
        name: str,
        obj_path: str,
        dims_mm: List[float],
        mass_g: float,
        material: str = "rigid",
        mesh_solver: str = "",
        qa_score: float = 0.0,
        gemini_model: str = "",
        clip_id: str = "",
        role: str = "workpiece",
        frame_appear: int = 0,
        frame_disappear: int = 0,
        confidence: float = 0.8,
        collision_obj_path: Optional[str] = None,
        force_upgrade: bool = False,
    ) -> Optional[Dict]:
        """
        Branch (3): Registers a reconstructed 3D object into the canonical library (or links
        a new source video to an existing canonical entry, upgrading the canonical mesh if
        the new mesh has a strictly higher QA score or `force_upgrade=True`).
        """
        if not name or not obj_path or not os.path.isfile(obj_path):
            return None
        fam = infer_semantic_family(name)
        existing = self.lookup_object(name, dims_mm=dims_mm, semantic_family=fam, min_similarity=0.72)
        obj_key = existing["object_key"] if existing else canonical_object_key(name)

        asset_dir = os.path.join(self.assets_dir, obj_key)
        os.makedirs(asset_dir, exist_ok=True)
        dst_obj = os.path.join(asset_dir, f"{obj_key}.obj")
        rel_obj = os.path.relpath(dst_obj, self.library_dir).replace("\\", "/")

        prev_qa = float(existing.get("qa_score", -1.0)) if existing else -1.0
        should_copy_mesh = (existing is None) or (not os.path.isfile(dst_obj)) or force_upgrade or (float(qa_score) > prev_qa + 0.01)

        if should_copy_mesh:
            shutil.copy2(obj_path, dst_obj)
            src_base = os.path.splitext(obj_path)[0]
            dst_base = os.path.splitext(dst_obj)[0]
            # Rewrite mtllib inside .obj so canonical asset is self-contained
            mtl_src = src_base + ".mtl"
            png_src = src_base + ".png"
            if os.path.isfile(mtl_src):
                mtl_dst = dst_base + ".mtl"
                mtl_txt = open(mtl_src, "r", encoding="utf-8", errors="ignore").read()
                if os.path.isfile(png_src):
                    shutil.copy2(png_src, dst_base + ".png")
                    mtl_txt = re.sub(r"map_Kd\s+\S+", f"map_Kd {obj_key}.png", mtl_txt)
                open(mtl_dst, "w", encoding="utf-8").write(mtl_txt)
                obj_txt = open(dst_obj, "r", encoding="utf-8", errors="ignore").read()
                obj_txt = re.sub(r"mtllib\s+\S+", f"mtllib {obj_key}.mtl", obj_txt)
                open(dst_obj, "w", encoding="utf-8").write(obj_txt)
            elif os.path.isfile(png_src):
                shutil.copy2(png_src, dst_base + ".png")
            col_src = collision_obj_path if (collision_obj_path and os.path.isfile(collision_obj_path)) else (src_base + "_collision.obj")
            if os.path.isfile(col_src):
                shutil.copy2(col_src, dst_base + "_collision.obj")

        yt_id = _extract_youtube_id(clip_id)
        yt_url = f"https://www.youtube.com/watch?v={yt_id}" if yt_id else ""
        src_entry = {
            "clip_id": clip_id,
            "youtube_id": yt_id,
            "youtube_url": yt_url,
            "role": role,
            "frame_appear": int(frame_appear),
            "frame_disappear": int(frame_disappear),
            "confidence": round(float(confidence), 3),
            "qa_score": round(float(qa_score), 3),
        }

        if existing is None:
            entry = {
                "object_key": obj_key,
                "canonical_name": name,
                "semantic_family": fam,
                "aliases": [name],
                "dims_mm": [round(float(v), 1) for v in (dims_mm or [0.0, 0.0, 0.0])[:3]],
                "mass_g": round(float(mass_g or 0.0), 1),
                "material": material or "rigid",
                "mesh_solver": mesh_solver,
                "qa_score": round(float(qa_score), 3),
                "gemini_model": gemini_model,
                "canonical_obj_rel": rel_obj,
                "mesh_url": f"/api/library/assets/{obj_key}/{obj_key}.obj",
                "texture_url": f"/api/library/assets/{obj_key}/{obj_key}.png" if os.path.isfile(os.path.join(asset_dir, f"{obj_key}.png")) else None,
                "has_collision_mesh": os.path.isfile(os.path.join(asset_dir, f"{obj_key}_collision.obj")),
                "variant_count": 1,
                "source_videos": [src_entry] if clip_id else [],
                "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }
            self.objects[obj_key] = entry
        else:
            entry = existing
            aliases = list(entry.get("aliases") or [])
            if name not in aliases:
                aliases.append(name)
            entry["aliases"] = aliases
            if should_copy_mesh:
                entry["dims_mm"] = [round(float(v), 1) for v in (dims_mm or entry.get("dims_mm") or [0.0, 0.0, 0.0])[:3]]
                entry["mass_g"] = round(float(mass_g or entry.get("mass_g") or 0.0), 1)
                entry["material"] = material or entry.get("material") or "rigid"
                entry["mesh_solver"] = mesh_solver or entry.get("mesh_solver") or ""
                entry["qa_score"] = round(float(qa_score), 3)
                if gemini_model:
                    entry["gemini_model"] = gemini_model
                entry["texture_url"] = f"/api/library/assets/{obj_key}/{obj_key}.png" if os.path.isfile(os.path.join(asset_dir, f"{obj_key}.png")) else entry.get("texture_url")
                entry["has_collision_mesh"] = os.path.isfile(os.path.join(asset_dir, f"{obj_key}_collision.obj"))
            if clip_id:
                sv = [s for s in (entry.get("source_videos") or []) if s.get("clip_id") != clip_id]
                sv.append(src_entry)
                entry["source_videos"] = sv
                entry["variant_count"] = max(int(entry.get("variant_count", 1)), len(sv))
            entry["updated_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()

        if clip_id:
            v_keys = list(self.videos.get(clip_id) or [])
            if obj_key not in v_keys:
                v_keys.append(obj_key)
            self.videos[clip_id] = v_keys

        return entry

    def sync_from_processed(
        self,
        processed_dir: Optional[str] = None,
        models_dir: Optional[str] = None,
    ) -> Dict[str, int]:
        """Scans all `*_trajectory.json` files and populates/updates the canonical 3D object library."""
        p_dir = processed_dir or os.path.join(REPO_ROOT, "data", "processed")
        m_dir = models_dir or os.path.join(REPO_ROOT, "data", "models")
        clips_scanned = 0
        objs_registered = 0
        if not os.path.isdir(p_dir):
            return {"clips_scanned": 0, "objects_registered": 0, "canonical_objects": len(self.objects)}

        for fname in sorted(os.listdir(p_dir)):
            if not fname.endswith("_trajectory.json"):
                continue
            cid = fname.replace("_trajectory.json", "")
            tp = os.path.join(p_dir, fname)
            try:
                tj = json.load(open(tp, "r", encoding="utf-8"))
            except Exception:
                continue
            clips_scanned += 1
            for o in (tj.get("scene_objects") or []):
                obj_url = o.get("obj_url") or ""
                if not obj_url:
                    continue
                obj_p = os.path.join(m_dir, os.path.basename(obj_url))
                if not os.path.isfile(obj_p):
                    continue
                vs = o.get("mesh_variants_scored") or []
                qa_score = float(vs[0].get("score", 0.7)) if vs else float(o.get("confidence", 0.7))
                reg = self.register_object(
                    name=o.get("name") or o.get("object_id") or "Rigid Object",
                    obj_path=obj_p,
                    dims_mm=o.get("dims_mm") or [60.0, 40.0, 40.0],
                    mass_g=float(o.get("mass_g") or 100.0),
                    material=o.get("material") or "rigid",
                    mesh_solver=o.get("mesh_solver") or "",
                    qa_score=qa_score,
                    gemini_model=o.get("gemini_model") or "",
                    clip_id=cid,
                    role=o.get("role") or "workpiece",
                    frame_appear=int(o.get("frame_appear") or 0),
                    frame_disappear=int(o.get("frame_disappear") or 0),
                    confidence=float(o.get("confidence") or 0.78),
                )
                if reg is not None:
                    objs_registered += 1
        self.save()
        return {
            "clips_scanned": clips_scanned,
            "objects_registered": objs_registered,
            "canonical_objects": len(self.objects),
        }

    def search(self, query: str = "", family: str = "") -> List[Dict]:
        """Lists canonical objects filtered by optional text query and semantic family."""
        q = (query or "").strip().lower()
        fam = (family or "").strip().lower()
        items = []
        for entry in self.objects.values():
            if fam and fam != "all" and (entry.get("semantic_family") or "").lower() != fam:
                continue
            if q:
                hay = " ".join(
                    [entry.get("canonical_name", ""), entry.get("object_key", ""), entry.get("semantic_family", ""), entry.get("material", "")]
                    + list(entry.get("aliases") or [])
                    + [s.get("clip_id", "") for s in (entry.get("source_videos") or [])]
                ).lower()
                if q not in hay:
                    continue
            items.append(entry)
        items.sort(key=lambda e: (len(e.get("source_videos") or []), float(e.get("qa_score", 0.0))), reverse=True)
        return items

    def export_object_zip_bytes(self, object_key: str) -> Optional[Tuple[str, bytes]]:
        """Builds a self-contained Praxis-ready `.zip` pack for a single canonical object."""
        entry = self.objects.get(object_key)
        if not entry:
            return None
        asset_dir = os.path.join(self.assets_dir, object_key)
        if not os.path.isdir(asset_dir):
            return None
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fn in sorted(os.listdir(asset_dir)):
                fp = os.path.join(asset_dir, fn)
                if os.path.isfile(fp):
                    zf.write(fp, arcname=f"{object_key}/{fn}")
            zf.writestr(f"{object_key}/metadata.json", json.dumps(entry, indent=2))
        return f"{object_key}_opsis_3d.zip", buf.getvalue()
