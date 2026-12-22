#!/usr/bin/env python3
"""
Download & extract the full 20-clip Opsis Studio demo corpus from GitHub Releases.

By default, a fresh `git clone` already includes a 3-clip showcase mini-pack
(PS5 DualSense Edge, Victorinox Club Knife, American Lock 1100) so Opsis Studio
launches immediately. Run this script to fetch all 20 YouTube clips, multi-model
3D meshes, and the Phase 8 Canonical 3D Object Library (~260 MB).
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
import zipfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_REPO = "silveremartin-dev/Opsis"
DEFAULT_TAG = "v1.0-demo-corpus"
DEFAULT_ASSET = "opsis_studio_bundle.zip"


def download_and_extract(repo: str, tag: str, asset: str, dest_dir: str) -> None:
    url = f"https://github.com/{repo}/releases/download/{tag}/{asset}"
    tmp_zip = os.path.join(dest_dir, f".{asset}.tmp")
    print(f"[Opsis] Downloading {url} ...")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            pct = min(100.0, (block_num * block_size) * 100.0 / total_size)
            mb_done = (block_num * block_size) / (1024 * 1024)
            mb_tot = total_size / (1024 * 1024)
            print(f"\r  Progress: {pct:5.1f}% ({mb_done:.1f} / {mb_tot:.1f} MB)", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, tmp_zip, reporthook=_progress)
        print()
        print(f"[Opsis] Extracting {asset} into {dest_dir} ...")
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(dest_dir)
            print(f"[OK] Extracted {len(zf.namelist())} files. Launch Opsis Studio on http://127.0.0.1:8065")
    finally:
        if os.path.isfile(tmp_zip):
            os.remove(tmp_zip)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download full 20-clip Opsis Studio demo bundle from GitHub Releases.")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="GitHub Release tag")
    ap.add_argument("--asset", default=DEFAULT_ASSET, help="Release zip filename")
    ap.add_argument("--dest", default=REPO_ROOT, help="Extraction root directory")
    args = ap.parse_args()
    download_and_extract(args.repo, args.tag, args.asset, args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
