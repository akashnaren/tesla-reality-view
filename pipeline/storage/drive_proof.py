"""Verify a Drive upload against the local final render. Tests pass fake metadata.

Metadata verification checks the supplied fields against the local file. It cannot
prove that Google Drive still holds the file without a live Drive fetch.
"""

from pathlib import Path

from pipeline.storage.config import load_config
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import load_manifest, save_manifest, stamp
from pipeline.storage.paths import PathEscape, contain_path
from pipeline.storage.workspace import locate_run


class DriveProofError(ValueError):
    """Drive proof failed; keep the local final render."""


def _parents(metadata):
    if "parents" not in metadata and "parent" not in metadata:
        return None
    parents = metadata.get("parents") if "parents" in metadata else metadata.get("parent")
    if parents is None:
        return None
    if isinstance(parents, str):
        return [parents]
    try:
        return list(parents)
    except TypeError:
        return None


def _size(metadata):
    if "size" not in metadata and "drive.size" not in metadata:
        return None
    size = metadata.get("size", metadata.get("drive.size"))
    if size is None:
        return None
    try:
        return int(size)
    except (TypeError, ValueError):
        return None


def _trashed_ok(metadata):
    if "trashed" not in metadata:
        return False
    return metadata.get("trashed") is False


def check_drive_metadata(local_path, metadata, config=None):
    """Run the four Drive-proof checks against a local file. Never deletes."""
    cfg = config or load_config()
    if not isinstance(metadata, dict):
        raise DriveProofError("Drive metadata must be an object")
    local_path = Path(local_path)
    if not local_path.is_file() or local_path.is_symlink():
        raise DriveProofError(f"local final render missing: {local_path}")
    hashes = file_hashes(local_path)
    reasons = []
    file_id = metadata.get("id") or metadata.get("file.id")
    folder = cfg["drive_folder_id"]
    if not file_id:
        reasons.append("Drive file.id is missing")
    parents = _parents(metadata)
    if not parents:
        reasons.append("Drive parents are missing or unverifiable")
    elif folder not in parents:
        reasons.append(f"Drive file is not parented in {folder}")
    if not _trashed_ok(metadata):
        reasons.append("Drive trashed field is missing or not false")
    drive_size = _size(metadata)
    if hashes["size"] <= 0:
        reasons.append("local final render size is 0")
    if drive_size is None:
        reasons.append("Drive size is missing")
    elif drive_size != hashes["size"]:
        reasons.append(
            f"Drive size {drive_size} != local size {hashes['size']}"
        )
    elif drive_size <= 0:
        reasons.append("Drive size is 0")
    md5 = metadata.get("md5Checksum") or metadata.get("md5")
    sha256 = metadata.get("sha256Checksum") or metadata.get("sha256")
    if md5:
        if str(md5).lower() != hashes["md5"]:
            reasons.append("md5Checksum does not match the local file")
    elif sha256:
        if str(sha256).lower() != hashes["sha256"]:
            reasons.append("sha256Checksum does not match the local file")
    else:
        reasons.append("Drive md5Checksum and sha256Checksum are both missing")
    if reasons:
        raise DriveProofError("; ".join(reasons))
    return {
        "file_id": file_id,
        "hashes": hashes,
        "metadata": dict(metadata),
    }


def fetch_drive_file(file_id, fetcher=None):
    """Return live Drive metadata, or None when no fetcher is available.

    This checkout has no Drive client. A missing fetch leaves the proof unverified.
    """
    if fetcher is None:
        return None
    return fetcher(file_id)


def _live_matches(local_hashes, live):
    if not isinstance(live, dict):
        return False
    live_id = live.get("id") or live.get("file.id")
    if not live_id:
        return False
    try:
        live_size = int(live.get("size"))
    except (TypeError, ValueError):
        return False
    live_md5 = live.get("md5Checksum") or live.get("md5")
    if live_size != local_hashes["size"] or live_size <= 0:
        return False
    if not live_md5 or str(live_md5).lower() != local_hashes["md5"]:
        return False
    return True


def verify_drive_proof(run_path, metadata, config=None, fetcher=None):
    """Run the four Drive-proof checks and append the record. Never deletes."""
    cfg = config or load_config()
    run_path = Path(run_path)
    if run_path.is_symlink():
        raise PathEscape(f"run directory must not be a symlink: {run_path}")
    contain_path(run_path, run_path.parent)
    manifest = load_manifest(run_path)
    export = manifest.get("export") or {}
    if not export.get("ready_for_drive"):
        raise DriveProofError("final render is not marked ready for Drive upload")
    local = run_path / export["path"]
    contain_path(local, run_path)
    checked = check_drive_metadata(local, metadata, config=cfg)
    hashes = checked["hashes"]
    file_id = checked["file_id"]
    drive_url = (
        metadata.get("webViewLink")
        or metadata.get("drive_url")
        or f"https://drive.google.com/file/d/{file_id}/view"
    )
    live = fetch_drive_file(file_id, fetcher=fetcher)
    verified = bool(live) and _live_matches(hashes, live) and (
        (live.get("id") or live.get("file.id")) == file_id
    )
    if live is not None and not verified:
        raise DriveProofError("live Drive file id, size, or md5 does not match")
    record = {
        "run_id": manifest["run_id"],
        "timestamp": stamp(),
        "filename": export["filename"],
        "path": export["path"],
        "size": hashes["size"],
        "md5": hashes["md5"],
        "sha256": hashes["sha256"],
        "drive_file_id": file_id,
        "drive_url": drive_url,
        "metadata": checked["metadata"],
        "verified": verified,
        "verification": "drive" if verified else "unverified",
    }
    proofs = [
        item
        for item in (manifest.get("drive_proofs") or [])
        if item.get("path") != export["path"]
    ]
    proofs.append(record)
    manifest["drive_proofs"] = proofs
    manifest["drive_proof"] = record
    manifest["checksum_gate_passes"] = 0
    manifest["status"] = "drive_verified" if verified else "drive_unverified"
    save_manifest(run_path, manifest)
    if manifest.get("real_render"):
        from pipeline.storage.cleanup import record_rollout_pass

        record_rollout_pass(
            run_path.parent, manifest["run_id"], real_render=True
        )
    return record


def proof_for_path(manifest, relative):
    for item in manifest.get("drive_proofs") or []:
        if item.get("path") == relative:
            return item
    proof = manifest.get("drive_proof")
    if isinstance(proof, dict) and proof.get("path") == relative:
        return proof
    return None


def reverify_file_proof(run_path, relative, config=None, fetcher=None):
    """Re-check one export path against its own stored proof and a live fetch."""
    run_path = Path(run_path)
    manifest = load_manifest(run_path)
    proof = proof_for_path(manifest, relative)
    if not isinstance(proof, dict):
        raise DriveProofError(f"no Drive proof for {relative}")
    if proof.get("verified") is not True:
        raise DriveProofError(f"Drive proof for {relative} is unverified")
    metadata = proof.get("metadata")
    if not isinstance(metadata, dict):
        raise DriveProofError("stored Drive proof has no metadata snapshot")
    local = run_path / relative
    contain_path(local, run_path)
    checked = check_drive_metadata(local, metadata, config=config)
    hashes = checked["hashes"]
    if proof.get("md5") and proof["md5"] != hashes["md5"]:
        raise DriveProofError("local final render changed after Drive proof")
    live = fetch_drive_file(proof.get("drive_file_id"), fetcher=fetcher)
    if live is None or not _live_matches(hashes, live):
        raise DriveProofError(f"Drive proof for {relative} is unverified")
    return checked


def reverify_stored_proof(run_path, config=None, fetcher=None):
    """Re-hash the local file and re-run the four checks. Never trust a stored flag."""
    run_path = Path(run_path)
    if run_path.is_symlink():
        raise PathEscape(f"run directory must not be a symlink: {run_path}")
    contain_path(run_path, run_path.parent)
    manifest = load_manifest(run_path)
    proof = manifest.get("drive_proof")
    if not isinstance(proof, dict):
        raise DriveProofError("stored Drive proof is missing")
    metadata = proof.get("metadata")
    if not isinstance(metadata, dict):
        raise DriveProofError("stored Drive proof has no metadata snapshot")
    export = manifest.get("export") or {}
    relative = proof.get("path") or export.get("path")
    if not relative:
        raise DriveProofError("export path is missing")
    local = run_path / relative
    contain_path(local, run_path)
    checked = check_drive_metadata(local, metadata, config=config)
    hashes = checked["hashes"]
    if proof.get("md5") and proof["md5"] != hashes["md5"]:
        raise DriveProofError("local final render changed after Drive proof")
    if proof.get("size") and int(proof["size"]) != hashes["size"]:
        raise DriveProofError("local final render size changed after Drive proof")
    if proof.get("verified") is True:
        live = fetch_drive_file(proof.get("drive_file_id"), fetcher=fetcher)
        if live is None or not _live_matches(hashes, live):
            raise DriveProofError("stored Drive proof is unverified")
    checked["verified"] = proof.get("verified") is True
    return checked


def prove_run(run_id, metadata, root=None, config=None):
    run_path = locate_run(run_id, root=root)
    return verify_drive_proof(run_path, metadata, config=config)
