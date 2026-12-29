"""Verify a Drive upload against the local final render. Tests pass fake metadata."""

from pathlib import Path

from pipeline.storage.config import load_config
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import load_manifest, save_manifest, stamp
from pipeline.storage.workspace import locate_run


class DriveProofError(ValueError):
    """Drive proof failed; keep the local final render."""


def _parents(metadata):
    parents = metadata.get("parents") or metadata.get("parent") or []
    if isinstance(parents, str):
        return [parents]
    return list(parents)


def _size(metadata):
    size = metadata.get("size", metadata.get("drive.size"))
    if size is None:
        return None
    return int(size)


def verify_drive_proof(run_path, metadata, config=None):
    """Run the four Drive-proof checks and append the record. Never deletes."""
    cfg = config or load_config()
    run_path = Path(run_path)
    manifest = load_manifest(run_path)
    export = manifest.get("export") or {}
    if not export.get("ready_for_drive"):
        raise DriveProofError("final render is not marked ready for Drive upload")
    local = run_path / export["path"]
    if not local.is_file():
        raise DriveProofError(f"local final render missing: {local}")
    hashes = file_hashes(local)
    reasons = []
    file_id = metadata.get("id") or metadata.get("file.id")
    folder = cfg["drive_folder_id"]
    if not file_id:
        reasons.append("Drive file.id is missing")
    if folder not in _parents(metadata):
        reasons.append(f"Drive file is not parented in {folder}")
    trashed = metadata.get("trashed")
    if trashed is True or str(trashed).lower() == "true":
        reasons.append("Drive file is trashed")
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
        if md5.lower() != hashes["md5"]:
            reasons.append("md5Checksum does not match the local file")
    elif sha256:
        if sha256.lower() != hashes["sha256"]:
            reasons.append("sha256Checksum does not match the local file")
    else:
        reasons.append("Drive md5Checksum and sha256Checksum are both missing")
    if reasons:
        raise DriveProofError("; ".join(reasons))
    drive_url = (
        metadata.get("webViewLink")
        or metadata.get("drive_url")
        or f"https://drive.google.com/file/d/{file_id}/view"
    )
    record = {
        "run_id": manifest["run_id"],
        "timestamp": stamp(),
        "filename": export["filename"],
        "size": hashes["size"],
        "md5": hashes["md5"],
        "drive_file_id": file_id,
        "drive_url": drive_url,
    }
    already = bool(manifest.get("drive_proof"))
    proofs = list(manifest.get("drive_proofs") or [])
    proofs.append(record)
    manifest["drive_proofs"] = proofs
    manifest["drive_proof"] = record
    manifest["checksum_gate_passes"] = 1 if not already else int(
        manifest.get("checksum_gate_passes") or 1
    )
    manifest["status"] = "drive_verified"
    save_manifest(run_path, manifest)
    return record


def prove_run(run_id, metadata, root=None, config=None):
    run_path = locate_run(run_id, root=root)
    return verify_drive_proof(run_path, metadata, config=config)
