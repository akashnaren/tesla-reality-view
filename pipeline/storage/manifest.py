"""Run manifest: every temp file created under the work root is recorded here."""

import fnmatch
import hashlib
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
        "unknown_paths": [],
        "record_outputs": True,
    }


SECRET_NAMES = {
    ".env",
    "credentials.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "id_ecdsa_sk",
}
SECRET_GLOBS = (
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.pkcs12",
    "*.keystore",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    "credentials*.json",
    "token*.json",
    "keys",
    "keys.*",
)
OPEN_STATUSES = {"", "created", "running"}


def is_secret_name(name):
    lowered = Path(name).name.lower()
    if lowered in SECRET_NAMES or lowered.startswith(".env."):
        return True
    return any(fnmatch.fnmatch(lowered, pattern) for pattern in SECRET_GLOBS)


def recording_open(manifest):
    """True while refresh may record files the open run just wrote."""
    if "record_outputs" in manifest:
        return bool(manifest.get("record_outputs"))
    return (manifest.get("status") or "") in OPEN_STATUSES


def is_manifest_backup(relative):
    name = Path(relative).name
    return name.startswith("manifest-") and name.endswith(".json")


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


def _file_digest(file_path):
    path = Path(file_path)
    if path.is_symlink() or not path.is_file():
        return None
    digest = hashlib.sha256()
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    finally:
        os.close(fd)
    return digest.hexdigest()


def _file_record(run_path, file_path, kind, origin="pipeline"):
    rel = str(Path(file_path).relative_to(run_path))
    try:
        info = Path(file_path).lstat()
        size = info.st_size
        mtime = info.st_mtime
    except OSError:
        size = 0
        mtime = 0
    if is_secret_name(rel):
        kind = "secret"
    elif is_manifest_backup(rel) or rel == MANIFEST_NAME:
        kind = "log"
    return {
        "path": rel,
        "kind": kind,
        "origin": origin,
        "bytes": size,
        "mtime": mtime,
        "sha256": _file_digest(file_path),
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


def record_written(file_path):
    """Record a file the pipeline just wrote. A missing manifest is left alone."""
    path = Path(file_path)
    if path.name == MANIFEST_NAME or path.name.endswith(".tmp"):
        return None
    for parent in path.parents:
        marker = parent / MANIFEST_NAME
        if marker.is_symlink() or not marker.is_file():
            continue
        try:
            contain_path(path, parent, allow_leaf_symlink=True)
            manifest = record_file(parent, path)
            return save_manifest(parent, manifest)
        except (PathEscape, OSError, FileNotFoundError, ValueError):
            return None
    return None


def _declared_files(work_path, declared):
    work_path = Path(work_path)
    found = []
    for relative in declared:
        target = work_path / relative
        if target.is_symlink() or not target.exists():
            continue
        if target.is_file():
            found.append(target)
            continue
        if not target.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = [
                name for name in dirnames if not (current / name).is_symlink()
            ]
            for name in filenames:
                child = current / name
                if child.is_symlink():
                    continue
                if child.is_file():
                    found.append(child)
    return found


def snapshot_declared_outputs(work_path, declared):
    """Hashes of declared files after begin and before the stage writes."""
    work_path = Path(work_path)
    snap = {}
    for path in _declared_files(work_path, declared):
        snap[str(path.relative_to(work_path))] = _file_digest(path)
    return snap


def _source_was_pipeline(manifest, run_path, source_root, relative, digest):
    if source_root is None or digest is None:
        return False
    source = Path(source_root) / relative
    if source.is_symlink() or not source.is_file():
        return False
    if _file_digest(source) != digest:
        return False
    try:
        rel = str(source.resolve().relative_to(Path(run_path).resolve()))
    except ValueError:
        return False
    for entry in manifest.get("files", []):
        if entry.get("path") == rel and entry.get("origin") == "pipeline":
            return recorded_file_matches(source, entry)
    return False


def record_stage_outputs(
    run_path, work_path, declared, before=None, source_root=None, failed=False
):
    """Record files this stage wrote. Copied or untouched files stay unknown.

    A successful stage may keep pipeline ownership on a copy only when the
    source was already recorded as pipeline-owned and the bytes still match.
    A failed stage records only files that are new or changed since begin.
    """
    run_path = Path(run_path)
    work_path = Path(work_path)
    if before is None or not (run_path / MANIFEST_NAME).is_file():
        return None
    manifest = load_manifest(run_path)
    for child in _declared_files(work_path, declared):
        try:
            contain_path(child, run_path, allow_leaf_symlink=True)
        except PathEscape:
            continue
        if child.name == MANIFEST_NAME:
            continue
        relative = str(child.relative_to(work_path))
        digest = _file_digest(child)
        wrote = relative not in before or before.get(relative) != digest
        copied_owned = (
            not failed
            and not wrote
            and _source_was_pipeline(manifest, run_path, source_root, relative, digest)
        )
        if not wrote and not copied_owned:
            continue
        manifest = record_file(run_path, child, manifest=manifest)
    return save_manifest(run_path, manifest)


def record_file(run_path, file_path, kind=None, manifest=None):
    run_path = Path(run_path)
    file_path = Path(file_path)
    contain_path(file_path, run_path, allow_leaf_symlink=True)
    manifest = manifest if manifest is not None else load_manifest(run_path)
    rel = str(file_path.relative_to(run_path))
    kind = kind or classify_kind(rel)
    files = [f for f in manifest.get("files", []) if f.get("path") != rel]
    files.append(_file_record(run_path, file_path, kind, origin="pipeline"))
    manifest["files"] = files
    unknown = [p for p in manifest.get("unknown_paths", []) if p != rel]
    manifest["unknown_paths"] = unknown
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


def snapshot_unknown_paths(run_path):
    """Paths already present before this run adopted the directory."""
    run_path = Path(run_path)
    found = []
    if not run_path.is_dir() or run_path.is_symlink():
        return found
    for path in iter_temp_files(run_path):
        found.append(str(path.relative_to(run_path)))
    return found


def recorded_file_matches(path, entry):
    """True when the file still matches the recorded hash, or size and mtime."""
    path = Path(path)
    if not isinstance(entry, dict):
        return False
    if not path.exists() and not path.is_symlink():
        return False
    try:
        info = path.lstat()
    except OSError:
        return False
    recorded_hash = entry.get("sha256")
    if recorded_hash and path.is_file() and not path.is_symlink():
        return _file_digest(path) == recorded_hash
    size = entry.get("bytes")
    mtime = entry.get("mtime")
    if size is None or mtime is None:
        return False
    return info.st_size == int(size) and abs(info.st_mtime - float(mtime)) < 1e-3


def refresh_manifest(run_path, manifest=None):
    run_path = Path(run_path)
    manifest = manifest if manifest is not None else load_manifest(run_path)
    previous = {entry.get("path"): entry for entry in manifest.get("files", [])}
    unknown = set(manifest.get("unknown_paths") or [])
    files = []
    for path in iter_temp_files(run_path):
        rel = str(path.relative_to(run_path))
        prior = previous.get(rel)
        if (
            prior
            and rel != MANIFEST_NAME
            and not recorded_file_matches(path, prior)
        ):
            # A changed file stays on its old record. Refresh must not adopt
            # the replacement as a pipeline file that cleanup may delete.
            # Do not add it to unknown_paths: that list means the directory
            # was adopted, and it would mark later pipeline files unknown.
            kept = dict(prior)
            kept["origin"] = "unknown"
            files.append(kept)
            continue
        if rel in unknown or (prior and prior.get("origin") == "unknown"):
            origin = "unknown"
            unknown.add(rel)
        elif prior and prior.get("origin") == "pipeline":
            origin = "pipeline"
        else:
            # A folder scan never marks a file generated. Only record_file,
            # called by the writer, sets pipeline ownership.
            origin = "unknown"
        files.append(_file_record(run_path, path, classify_kind(rel), origin=origin))
    manifest["files"] = files
    manifest["unknown_paths"] = sorted(unknown)
    return save_manifest(run_path, manifest)
