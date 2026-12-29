"""Mark the final render ready for Google Drive upload. Does not upload or delete."""

from pathlib import Path

from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import (
    is_secret_name,
    load_manifest,
    record_file,
    save_manifest,
    stamp,
)
from pipeline.storage.paths import (
    PathEscape,
    contain_path,
    exclusive_replace_copy,
    is_protected,
    safe_mkdir,
    same_file,
)
from pipeline.storage.workspace import locate_run


class ExportError(ValueError):
    """The final render cannot be marked ready."""


def _is_source_clip(path, manifest):
    for clip in manifest.get("source_clips", []):
        if same_file(path, clip):
            return True
    return False


def _contain_run_path(run_path):
    run_path = Path(run_path)
    if run_path.is_symlink():
        raise PathEscape(f"run directory must not be a symlink: {run_path}")
    contain_path(run_path, run_path.parent)
    return run_path


def export_final(run_path, final_path, filename=None, replace=False):
    """Copy the final render into export/ and mark it ready for Drive upload.

    Source TeslaCam clips are refused. The original final file is left in place.
    An existing export/<name> is left unchanged unless replace is true.
    """
    run_path = _contain_run_path(run_path)
    final_path = Path(final_path)
    if is_secret_name(final_path.name) or (filename and is_secret_name(filename)):
        raise ExportError(f"refusing to export a secret-looking file: {final_path.name}")
    if not final_path.is_file() or final_path.is_symlink():
        raise ExportError(f"final render missing: {final_path}")
    if is_protected(final_path):
        raise ExportError(f"refusing to export a protected path: {final_path}")
    manifest = load_manifest(run_path)
    if _is_source_clip(final_path, manifest):
        raise ExportError("source TeslaCam clips are never exported as the final render")
    if final_path.stat().st_size <= 0:
        raise ExportError("final render is empty")
    export_dir = run_path / "export"
    if export_dir.is_symlink() or (export_dir.exists() and not export_dir.is_dir()):
        raise PathEscape(f"export directory must be a real directory: {export_dir}")
    contain_path(export_dir, run_path)
    safe_mkdir(export_dir, run_path)
    contain_path(export_dir, run_path)
    dest_name = filename or final_path.name
    if "/" in dest_name or dest_name in {".", ".."}:
        raise ExportError(f"invalid export filename: {dest_name!r}")
    dest = export_dir / dest_name
    if dest.is_symlink() or dest.exists():
        contain_path(dest, run_path)
    else:
        contain_path(dest, run_path)
    if dest.is_symlink():
        raise PathEscape(f"export destination must not be a symlink: {dest}")
    if dest.exists() and not replace:
        raise ExportError(
            f"export destination already exists: {dest.name}; pass replace to overwrite"
        )
    if dest.exists() and same_file(final_path, dest):
        contain_path(dest, run_path)
    else:
        exclusive_replace_copy(final_path, dest, run_path)
    contain_path(dest, run_path)
    hashes = file_hashes(dest)
    record = {
        "ready_for_drive": True,
        "filename": dest_name,
        "path": str(dest.relative_to(run_path)),
        "size": hashes["size"],
        "md5": hashes["md5"],
        "sha256": hashes["sha256"],
        "exported": stamp(),
        "source": str(final_path),
    }
    manifest["export"] = record
    manifest["status"] = "ready_for_drive"
    record_file(run_path, dest, kind="final", manifest=manifest)
    save_manifest(run_path, manifest)
    return record


def export_run(run_id, final_path, root=None, filename=None, replace=False):
    run_path = locate_run(run_id, root=root)
    return export_final(run_path, final_path, filename=filename, replace=replace)
