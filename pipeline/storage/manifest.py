"""Run manifest: every temp file created under the work root is recorded here."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from pipeline.storage.paths import (
    PathEscape,
    contain_path,
    exclusive_replace_bytes,
    is_under,
    safe_read_text,
)

MANIFEST_NAME = "run-manifest.json"
SKIP_DIR_NAMES = {".generations"}
INSTALL_LINKS = {"pipeline", ".venv", "envs", "third_party"}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def manifest_path(run_path):
    return Path(run_path) / MANIFEST_NAME


def empty_manifest(run_id, run_path, source_clips=None):
    return {
        "run_id": run_id,
        "run_path": str(run_path),
        "created": stamp(),
        "updated": stamp(),
        "status": "created",
        "source_clips": [str(p) for p in (source_clips or [])],
        "files": [],
        "export": None,
        "drive_proof": None,
        "drive_proofs": [],
        "checksum_gate_passes": 0,
    }


def load_manifest(run_path):
    path = manifest_path(run_path)
    if path.is_symlink():
        raise PathEscape(f"run manifest must not be a symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(safe_read_text(path, run_path))


def save_manifest(run_path, manifest):
    run_path = Path(run_path)
    path = manifest_path(run_path)
    if path.is_symlink():
        raise PathEscape(f"run manifest must not be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(manifest)
    manifest["updated"] = stamp()
    payload = (json.dumps(manifest, indent=1, allow_nan=False) + "\n").encode()
    exclusive_replace_bytes(path, payload, run_path)
    return manifest


def _file_record(run_path, file_path, kind):
    rel = str(Path(file_path).relative_to(run_path))
    try:
        size = Path(file_path).lstat().st_size
        mtime = Path(file_path).lstat().st_mtime
    except OSError:
        size = 0
        mtime = 0
    return {
        "path": rel,
        "kind": kind,
        "bytes": size,
        "mtime": mtime,
        "recorded": stamp(),
    }


def retained_run_kind(relative):
    """Stage hashes and alignment inputs stay past a clean encode."""
    rel = relative.replace("\\", "/")
    padded = f"/{rel}/"
    if rel.startswith("work/run/stage-hashes/") or "/work/run/stage-hashes/" in padded:
        return "stage_hash"
    if rel.startswith("work/run/align-inputs/") or "/work/run/align-inputs/" in padded:
        return "align_input"
    return None


def classify_kind(relative):
    rel = relative.replace("\\", "/")
    name = Path(rel).name.lower()
    suffix = Path(rel).suffix.lower()
    retained = retained_run_kind(rel)
    if retained:
        return retained
    if rel == MANIFEST_NAME or rel.endswith(".log") or "/logs/" in f"/{rel}":
        return "log"
    if rel.startswith("releases/") or "/releases/" in f"/{rel}":
        return "published"
    if rel.startswith("export/") or name in {"final.mp4", "final.mov"}:
        return "final"
    if suffix in {".mp4", ".mov"}:
        if "clip" in rel or rel.startswith("clips/") or "/clips/" in f"/{rel}":
            return "scratch"
        return "final"
    if suffix in {".png", ".jpg", ".jpeg", ".exr", ".webp"}:
        return "frame"
    if suffix in {".ply", ".splat", ".npz"} and "mesh" in rel:
        return "mesh"
    if suffix in {".ply", ".splat"}:
        return "splat"
    if suffix in {".zip", ".tar", ".tgz", ".gz"}:
        return "archive"
    if "clip" in rel:
        return "scratch"
    return "intermediate"


def record_file(run_path, file_path, kind=None, manifest=None):
    run_path = Path(run_path)
    file_path = Path(file_path)
    contain_path(file_path, run_path, allow_leaf_symlink=True)
    manifest = manifest if manifest is not None else load_manifest(run_path)
    rel = str(file_path.relative_to(run_path))
    kind = kind or classify_kind(rel)
    files = [f for f in manifest.get("files", []) if f.get("path") != rel]
    files.append(_file_record(run_path, file_path, kind))
    manifest["files"] = files
    return manifest


def iter_temp_files(run_path):
    """Yield files created in the run dir. Do not follow installation symlinks."""
    run_path = Path(run_path)
    for dirpath, dirnames, filenames in os.walk(run_path, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [
            name
            for name in dirnames
            if name not in INSTALL_LINKS
            and not (current / name).is_symlink()
        ]
        if current == run_path:
            dirnames[:] = [name for name in dirnames if name not in INSTALL_LINKS]
        for name in filenames:
            path = current / name
            if path.name == MANIFEST_NAME + ".tmp":
                continue
            if path.is_symlink() and not is_under(path, run_path):
                continue
            try:
                contain_path(path, run_path, allow_leaf_symlink=True)
            except PathEscape:
                continue
            yield path


def refresh_manifest(run_path, manifest=None):
    run_path = Path(run_path)
    manifest = manifest if manifest is not None else load_manifest(run_path)
    seen = set()
    files = []
    for path in iter_temp_files(run_path):
        rel = str(path.relative_to(run_path))
        seen.add(rel)
        files.append(_file_record(run_path, path, classify_kind(rel)))
    manifest["files"] = files
    return save_manifest(run_path, manifest)
