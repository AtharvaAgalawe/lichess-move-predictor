"""Download the official Stockfish binary for this machine into tools/stockfish/."""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

import httpx

from .config import TOOLS_DIR

API_LATEST = "https://api.github.com/repos/official-stockfish/Stockfish/releases/latest"
USER_AGENT = "lichess-move-predictor-experiment/0.1"


def _asset_name() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows":
        if "arm" in machine or "aarch64" in machine:
            return "stockfish-windows-arm64-universal.zip"
        return "stockfish-windows-x86-64-universal.zip"
    if system == "linux":
        if "arm" in machine or "aarch64" in machine:
            return "stockfish-linux-arm64-universal.tar.gz"
        return "stockfish-linux-x86-64-universal.tar.gz"
    if system == "darwin":
        return "stockfish-macos-universal.tar.gz"
    raise RuntimeError(f"Unsupported platform: {system}/{machine}")


def _binary_score(path: Path) -> int:
    name = path.name.lower()
    if path.suffix.lower() not in {".exe", ""}:
        return -1
    if "stockfish" not in name:
        return -1
    score = 0
    # Prefer the fastest supported build when the universal archive has several.
    for variant, points in (("avx2", 40), ("bmi2", 35), ("sse41-popcnt", 30), ("x86-64", 20)):
        if variant in name:
            score = max(score, points)
    if "src" in path.parts or "source" in name:
        return -1
    return score


def _pick_binary(paths: list[Path]) -> Path:
    candidates = [(p, _binary_score(p)) for p in paths]
    candidates = [(p, s) for p, s in candidates if s >= 0]
    if not candidates:
        raise RuntimeError("No Stockfish binary found in downloaded archive")
    candidates.sort(key=lambda item: (item[1], len(item[0].name)), reverse=True)
    return candidates[0][0]


def download_stockfish(dest_dir: Path | None = None, *, force: bool = False) -> Path:
    dest_dir = dest_dir or (TOOLS_DIR / "stockfish")
    dest_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "stockfish.exe" if os.name == "nt" else "stockfish"
    target = dest_dir / exe_name
    if target.exists() and not force:
        print(f"Stockfish already at {target}")
        return target

    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    with httpx.Client(headers=headers, timeout=120.0, follow_redirects=True) as client:
        release = client.get(API_LATEST)
        release.raise_for_status()
        meta = release.json()
        asset_name = _asset_name()
        asset = next((a for a in meta["assets"] if a["name"] == asset_name), None)
        if asset is None:
            available = ", ".join(a["name"] for a in meta["assets"])
            raise RuntimeError(f"Asset {asset_name} not found in release {meta.get('tag_name')}: {available}")
        print(f"Downloading {asset_name} ({asset['size'] / 1e6:.1f} MB) from {meta.get('tag_name')}")
        response = client.get(asset["browser_download_url"])
        response.raise_for_status()
        payload = response.content

    extract_dir = dest_dir / "extracted"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)
    paths: list[Path] = []
    if asset_name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(extract_dir)
            paths = [extract_dir / name for name in archive.namelist()]
    else:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            archive.extractall(extract_dir, filter="data")
            paths = [extract_dir / member.name for member in archive.getmembers() if member.isfile()]
    binary = _pick_binary([p for p in paths if p.is_file()])
    shutil.copy2(binary, target)
    if os.name != "nt":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    (dest_dir / "SOURCE.txt").write_text(
        f"Stockfish {meta.get('tag_name')} - {asset_name}\n{asset['browser_download_url']}\n",
        encoding="utf-8",
    )
    print(f"Installed {target} (from {binary.name})")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    target = download_stockfish(force=args.force)
    print(target)


if __name__ == "__main__":
    main()
