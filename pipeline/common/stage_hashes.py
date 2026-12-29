"""Content hashes and frozen alignment inputs for a drive render.

Hashes cover array contents, not zip timestamps, so two identical stages match
even when np.savez writes a new archive.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from pipeline.groundtex.rear_align import _frames
from pipeline.storage.manifest import (
    pipeline_wrote,
    record_written,
    refuse_unrecorded_write,
    run_manifest_parent,
)

# Each stage owns one file. A later stage must not rewrite an earlier stage's
# declared drive output, or resume marks the earlier stage invalid.
HASH_DIR = Path("work/run/stage-hashes")
ALIGN_DIR = Path("work/run/align-inputs")


def hash_path(stage):
    return HASH_DIR / f"{stage}.json"


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    path = Path(path)
    if not path.is_file():
        return None
    return _sha_bytes(path.read_bytes())


def hash_npz(path):
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with np.load(path) as bundle:
        for key in sorted(bundle.files):
            array = np.ascontiguousarray(bundle[key])
            digest.update(key.encode())
            digest.update(str(array.dtype).encode())
            digest.update(np.asarray(array.shape, np.int64).tobytes())
            digest.update(array.tobytes())
    return digest.hexdigest()


def hash_tree(path):
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    for file in files:
        digest.update(str(file.relative_to(path)).encode())
        digest.update(b"\0")
        digest.update(file.read_bytes())
    return digest.hexdigest()


def write_hashes(stage, update):
    path = hash_path(stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    recorded = refuse_unrecorded_write(path)
    tmp = path.with_suffix(".tmp")
    refuse_unrecorded_write(tmp)
    doc = json.loads(path.read_text()) if recorded and path.is_file() else {}
    doc.update(update)
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    record_written(path.resolve())
    return doc


def record_poses():
    return write_hashes(
        "poses",
        dict(
            cross_tracks=hash_npz("work/poses/cross-tracks.npz"),
            offline_poses=hash_npz("poses/ego_v1.npz"),
            offline_fit=hash_npz("work/poses/offline-fit.npz"),
        ),
    )


def record_road():
    return write_hashes(
        "road",
        dict(
            road_trajectory=hash_npz("poses/ego.npz"),
            road_trajectory_causal=hash_npz("poses/ego_causal.npz"),
        ),
    )


def _remove_pipeline_files(root):
    """Delete only recorded pipeline files. Leave every other file in place."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [name for name in dirnames if not (current / name).is_symlink()]
        for name in filenames:
            child = current / name
            if child.is_symlink() or not child.is_file():
                continue
            if pipeline_wrote(child):
                child.unlink()


def _copy_written(source, dest):
    """Copy one pipeline-written file, then record that exact destination."""
    source = Path(source)
    dest = Path(dest)
    if run_manifest_parent(source) is not None and not pipeline_wrote(source):
        return
    if dest.exists() or dest.is_symlink():
        if run_manifest_parent(dest) is None:
            return
        refuse_unrecorded_write(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    record_written(dest.resolve())


def _copy_written_tree(source, dest):
    """Copy each regular file under source and record that destination path.

    The walk copies files this writer is creating. It does not decide ownership
    of files already sitting in the destination.
    """
    source = Path(source)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [name for name in dirnames if not (current / name).is_symlink()]
        for name in filenames:
            child = current / name
            if child.is_symlink() or not child.is_file():
                continue
            _copy_written(child, dest / child.relative_to(source))


def snapshot_alignment_inputs(atlas="work/run/atlas", state="work/run/atlas-state", rig="calib/rig.json"):
    """Keep the first atlas, unused rear frames, and the rig rear_align will score."""
    atlas = Path(atlas)
    state = Path(state)
    rig = Path(rig)
    dest = ALIGN_DIR
    if dest.exists():
        _remove_pipeline_files(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if atlas.is_dir():
        _copy_written_tree(atlas, dest / "first-atlas")
    if (state / "observations.json").is_file():
        _copy_written(state / "observations.json", dest / "observations.json")
    if rig.is_file():
        _copy_written(rig, dest / "rig-before.json")
    frames = []
    rig_doc = json.loads(rig.read_text()) if rig.is_file() else {}
    if "back" in rig_doc.get("cameras", {}) and (state / "observations.json").is_file():
        frames = [int(row["n"]) for row in _frames(state)]
    frames_path = dest / "frames.json"
    refuse_unrecorded_write(frames_path)
    frames_path.write_text(json.dumps(frames) + "\n")
    record_written(frames_path.resolve())
    return write_hashes(
        "atlas",
        dict(
            first_atlas=hash_tree(dest / "first-atlas"),
            rig_before=hash_file(dest / "rig-before.json"),
            align_frames=_sha_bytes((dest / "frames.json").read_bytes()),
        ),
    )


def record_rig_after(rig="calib/rig.json"):
    return write_hashes("atlas", dict(rig_after=hash_file(rig)))
