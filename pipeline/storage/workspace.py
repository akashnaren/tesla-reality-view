"""Create a per-run workspace under the Mac cache work root and keep its manifest."""

import json
from pathlib import Path

from pipeline.storage.config import cache_home, load_config
from pipeline.storage.disk import check_disk_pressure
from pipeline.storage.manifest import (
    empty_manifest,
    load_manifest,
    recording_open,
    refresh_manifest,
    save_manifest,
    snapshot_unknown_paths,
)
from pipeline.storage.paths import (
    PathEscape,
    authorize_runs_root,
    contain_run,
    default_runs_root,
    exclusive_replace_bytes,
    iter_files_nofollow,
    safe_mkdir,
    safe_read_text,
    validate_run_id,
)


INDEX_NAME = "by-name.json"


def index_path(root):
    return Path(root) / INDEX_NAME


def read_index(root):
    path = index_path(root)
    if path.is_symlink():
        raise PathEscape(f"run index must not be a symlink: {path}")
    if not path.is_file():
        return {}
    return json.loads(safe_read_text(path, root))


def write_index(root, index):
    path = index_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(index, indent=1) + "\n").encode()
    exclusive_replace_bytes(path, payload, root)


def source_clip_paths(footage):
    footage = Path(footage)
    if footage.is_file() and not footage.is_symlink():
        return [footage]
    return sorted(iter_files_nofollow(footage, suffix=".mp4"))


def _runs_root(config=None, env=None, root=None):
    if root is not None:
        runs = Path(root)
        authorize_runs_root(runs, config=config, env=env)
        return runs
    return default_runs_root(config=config, env=env)


def prepare_run(
    run_id,
    footage=None,
    config=None,
    env=None,
    root=None,
    usage=None,
    estimated_working_space=None,
):
    """Disk-check, create runs/<run_id>/, and write the temp-file manifest."""
    cfg = config or load_config()
    run_id = validate_run_id(run_id)
    runs = _runs_root(config=cfg, env=env, root=root)
    runs.mkdir(parents=True, exist_ok=True)
    authorize_runs_root(runs, config=cfg, env=env)
    pressure = check_disk_pressure(
        runs,
        footage=footage,
        config=cfg,
        usage=usage,
        estimated_working_space=estimated_working_space,
    )
    path = contain_run(runs, run_id)
    if path.is_symlink():
        raise PathEscape(f"run directory must not be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)
    contain_run(runs, run_id)
    preexisting = []
    if not manifest_exists(path):
        preexisting = [
            rel
            for rel in snapshot_unknown_paths(path)
            if rel != "runner.lock"
        ]
    safe_mkdir(path / "logs", path)
    clips = source_clip_paths(footage) if footage else []
    if manifest_exists(path):
        manifest = load_manifest(path)
        if not recording_open(manifest):
            # Classify files that appeared while the run was closed before
            # this resume starts recording again.
            refresh_manifest(path)
            manifest = load_manifest(path)
        manifest["source_clips"] = [str(p) for p in clips] or manifest.get(
            "source_clips", []
        )
        manifest["status"] = "running"
        manifest["encode_complete"] = False
        manifest["record_outputs"] = True
        save_manifest(path, manifest)
    else:
        manifest = empty_manifest(run_id, path, source_clips=clips)
        manifest["status"] = "running"
        manifest["encode_complete"] = False
        manifest["record_outputs"] = True
        manifest["unknown_paths"] = preexisting
        save_manifest(path, manifest)
    refresh_manifest(path)
    index = read_index(runs)
    index[run_id] = {"run_id": run_id, "path": str(path)}
    write_index(runs, index)
    return {
        "run_id": run_id,
        "path": path,
        "runs_root": runs,
        "cache_home": cache_home(config=cfg, env=env) if root is None else runs.parent,
        "disk": pressure,
        "manifest": load_manifest(path),
    }


def manifest_exists(run_path):
    path = Path(run_path)
    if path.is_symlink():
        return False
    return (path / "run-manifest.json").is_file()


def locate_run(name, config=None, env=None, root=None, legacy_home=None):
    """Find a run by drive name. Prefer the cache work root, then legacy work/drives."""
    name = validate_run_id(name)
    runs = _runs_root(config=config, env=env, root=root)
    candidate = contain_run(runs, name)
    if candidate.is_dir() and (
        (candidate / "manifest.json").is_file()
        or (candidate / "run-manifest.json").is_file()
    ):
        return candidate
    if legacy_home is not None:
        legacy_base = Path(legacy_home) / "work/drives"
        legacy = legacy_base / name
        if legacy.is_symlink():
            raise PathEscape(f"legacy run directory must not be a symlink: {legacy}")
        if (legacy / "manifest.json").is_file():
            return legacy
    raise FileNotFoundError(f"no run workspace for {name}")


def resume_base(name, footage=None, config=None, env=None, root=None, legacy_home=None,
                usage=None, estimated_working_space=None):
    """Resume a cache run, or a leftover work/drives run, otherwise create a cache run."""
    name = validate_run_id(name)
    try:
        existing = locate_run(
            name, config=config, env=env, root=root, legacy_home=legacy_home
        )
    except FileNotFoundError:
        existing = None
    runs = _runs_root(config=config, env=env, root=root)
    cache = contain_run(runs, name)
    if existing is not None and existing == cache:
        return prepare_run(
            name,
            footage=footage,
            config=config,
            env=env,
            root=root,
            usage=usage,
            estimated_working_space=estimated_working_space,
        )
    if existing is not None:
        pressure = check_disk_pressure(
            existing,
            footage=footage,
            config=config,
            usage=usage,
            estimated_working_space=estimated_working_space,
        )
        return {
            "run_id": name,
            "path": existing,
            "runs_root": runs,
            "cache_home": cache_home(config=config, env=env) if root is None else runs.parent,
            "disk": pressure,
            "manifest": None,
            "legacy": True,
        }
    return prepare_run(
        name,
        footage=footage,
        config=config,
        env=env,
        root=root,
        usage=usage,
        estimated_working_space=estimated_working_space,
    )


def mark_failed(run_path):
    if not manifest_exists(run_path):
        return None
    manifest = load_manifest(run_path)
    manifest["status"] = "failed"
    manifest["encode_complete"] = False
    return save_manifest(run_path, manifest)


def should_mark_encoded(only=None):
    """A --only stage is a partial run and must not count as a finished encode."""
    return not only


def mark_encoded(run_path, only=None):
    if not should_mark_encoded(only):
        return None
    if not manifest_exists(run_path):
        return None
    manifest = load_manifest(run_path)
    manifest["status"] = "encoded"
    manifest["encode_complete"] = True
    manifest["real_render"] = True
    return save_manifest(run_path, manifest)
