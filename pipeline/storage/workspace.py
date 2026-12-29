"""Create a per-run workspace under the Mac cache work root and keep its manifest."""

import json
from pathlib import Path

from pipeline.storage.config import cache_home, load_config
from pipeline.storage.disk import check_disk_pressure
from pipeline.storage.manifest import (
    empty_manifest,
    load_manifest,
    refresh_manifest,
    save_manifest,
)
from pipeline.storage.paths import default_runs_root, run_dir


INDEX_NAME = "by-name.json"


def index_path(root):
    return Path(root) / INDEX_NAME


def read_index(root):
    path = index_path(root)
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def write_index(root, index):
    path = index_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=1) + "\n")


def source_clip_paths(footage):
    footage = Path(footage)
    if footage.is_file():
        return [footage]
    return sorted(p for p in footage.rglob("*.mp4") if p.is_file())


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
    runs = Path(root) if root is not None else default_runs_root(config=cfg, env=env)
    runs.mkdir(parents=True, exist_ok=True)
    pressure = check_disk_pressure(
        runs,
        footage=footage,
        config=cfg,
        usage=usage,
        estimated_working_space=estimated_working_space,
    )
    path = run_dir(run_id, config=cfg, env=env, root=runs)
    path.mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir(exist_ok=True)
    clips = source_clip_paths(footage) if footage else []
    if manifest_exists(path):
        manifest = load_manifest(path)
        manifest["source_clips"] = [str(p) for p in clips] or manifest.get(
            "source_clips", []
        )
        manifest["status"] = "running"
        save_manifest(path, manifest)
    else:
        manifest = empty_manifest(run_id, path, source_clips=clips)
        manifest["status"] = "running"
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
    return (Path(run_path) / "run-manifest.json").is_file()


def locate_run(name, config=None, env=None, root=None, legacy_home=None):
    """Find a run by drive name. Prefer the cache work root, then legacy work/drives."""
    runs = Path(root) if root is not None else default_runs_root(config=config, env=env)
    candidate = runs / name
    if (candidate / "manifest.json").is_file() or (candidate / "run-manifest.json").is_file():
        return candidate
    if legacy_home is not None:
        legacy = Path(legacy_home) / "work/drives" / name
        if (legacy / "manifest.json").is_file():
            return legacy
    raise FileNotFoundError(f"no run workspace for {name}")


def mark_failed(run_path):
    manifest = load_manifest(run_path)
    manifest["status"] = "failed"
    return save_manifest(run_path, manifest)


def mark_encoded(run_path):
    manifest = load_manifest(run_path)
    manifest["status"] = "encoded"
    return save_manifest(run_path, manifest)
