"""Content hashes and frozen alignment inputs for a drive render.

Hashes cover array contents, not zip timestamps, so two identical stages match
even when np.savez writes a new archive.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from pipeline.groundtex.rear_align import _frames

HASH_FILE = Path("work/run/stage-hashes.json")
ALIGN_DIR = Path("work/run/align-inputs")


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


def _read_hashes():
    if HASH_FILE.is_file():
        return json.loads(HASH_FILE.read_text())
    return {}


def write_hashes(update):
    HASH_FILE.parent.mkdir(parents=True, exist_ok=True)
    doc = _read_hashes()
    doc.update(update)
    tmp = HASH_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    tmp.replace(HASH_FILE)
    return doc


def record_poses():
    return write_hashes(
        dict(
            cross_tracks=hash_npz("work/poses/cross-tracks.npz"),
            offline_poses=hash_npz("poses/ego_v1.npz"),
            offline_fit=hash_npz("work/poses/offline-fit.npz"),
        )
    )


def record_road():
    return write_hashes(
        dict(
            road_trajectory=hash_npz("poses/ego.npz"),
            road_trajectory_causal=hash_npz("poses/ego_causal.npz"),
        )
    )


def snapshot_alignment_inputs(atlas="work/run/atlas", state="work/run/atlas-state", rig="calib/rig.json"):
    """Keep the first atlas, unused rear frames, and the rig rear_align will score."""
    atlas = Path(atlas)
    state = Path(state)
    rig = Path(rig)
    dest = ALIGN_DIR
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if atlas.is_dir():
        shutil.copytree(atlas, dest / "first-atlas")
    if (state / "observations.json").is_file():
        shutil.copy2(state / "observations.json", dest / "observations.json")
    if rig.is_file():
        shutil.copy2(rig, dest / "rig-before.json")
    frames = []
    rig_doc = json.loads(rig.read_text()) if rig.is_file() else {}
    if "back" in rig_doc.get("cameras", {}) and (state / "observations.json").is_file():
        frames = [int(row["n"]) for row in _frames(state)]
    (dest / "frames.json").write_text(json.dumps(frames) + "\n")
    return write_hashes(
        dict(
            first_atlas=hash_tree(dest / "first-atlas"),
            rig_before=hash_file(dest / "rig-before.json"),
            align_frames=_sha_bytes((dest / "frames.json").read_bytes()),
        )
    )


def record_rig_after(rig="calib/rig.json"):
    return write_hashes(dict(rig_after=hash_file(rig)))
