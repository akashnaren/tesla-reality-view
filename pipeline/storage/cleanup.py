"""Dispose of render working files inside the work root only.

Dry-run is the default. Pass apply=True to delete eligible scratch and
intermediates. Final-video deletion stays report-only until config says
otherwise and two checksum-gate renders have passed. Source TeslaCam clips
are never deleted. Published scenes and live symlink targets are never deleted.
A generated working file is deleted only after a full encode and a live
re-verified Drive proof. Failed or incomplete runs keep every working file.
`cleanup --failed` is the manual path for those leftovers. It stays a dry-run
unless `--apply` is also passed, and it is never called by the runner.
A later resume re-extracts cleaned frames from the source clips.
"""

import fcntl
import json
import os
import stat
import sys
import time
from pathlib import Path

from pipeline.storage.config import load_config
from pipeline.storage.drive_proof import DriveProofError, reverify_file_proof
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import (
    MANIFEST_NAME,
    is_manifest_backup,
    is_secret_name,
    load_manifest,
    refresh_manifest,
    retained_run_kind,
)
from pipeline.storage.paths import (
    PathEscape,
    abspath,
    authorize_runs_root,
    contain_path,
    contain_run,
    default_runs_root,
    exclusive_replace_bytes,
    is_protected,
    refuse_bot_box_root,
    refuse_symlink,
    same_file,
    unlink_contained,
    validate_run_id,
)

SCRATCH_KINDS = {"scratch", "frame", "intermediate"}
CACHE_KINDS = {"mesh", "splat", "archive"}
LOG_KINDS = {"log"}
RETAINED_KINDS = {"stage_hash", "align_input"}
KEEP_NAMES = {MANIFEST_NAME, "manifest.json", "runner.lock"}
PIPELINE_DIRS = {
    "frames",
    "logs",
    "work",
    "export",
    "mesh",
    "depth",
    "full",
    "clips",
    "out",
    ".generations",
    "releases",
}
KEEP_KINDS = {"published"}
ROLLOUT_NAME = "cleanup-rollout.json"


class CleanupError(RuntimeError):
    """Cleanup refused a delete or hit a partial failure."""


def _now(now):
    return time.time() if now is None else float(now)


def _age_hours(mtime, now):
    return max(0.0, (now - float(mtime or 0)) / 3600.0)


def _age_days(mtime, now):
    return _age_hours(mtime, now) / 24.0


def rollout_path(runs_root):
    return Path(runs_root).parent / ROLLOUT_NAME


def load_rollout(runs_root):
    """Read the rollout receipt. Cleanup must not trust this file."""
    path = rollout_path(runs_root)
    if path.is_symlink() or not path.is_file():
        return {"checksum_gate_passes": 0, "runs": []}
    return json.loads(path.read_text())


def verified_rollout(runs_root, config=None, fetcher=None):
    """Count real renders whose Drive proof still re-verifies. Ignore the receipt file."""
    runs = []
    for run_path in iter_run_dirs(runs_root):
        try:
            manifest = load_manifest(run_path)
        except (OSError, ValueError, PathEscape):
            continue
        if not manifest.get("real_render"):
            continue
        if not proof_is_current(run_path, config=config, fetcher=fetcher):
            continue
        run_id = manifest.get("run_id")
        try:
            run_id = validate_run_id(run_id)
        except ValueError:
            continue
        if run_id not in runs:
            runs.append(run_id)
    return {"checksum_gate_passes": len(runs), "runs": runs}


def record_rollout_pass(runs_root, run_id, real_render=False):
    """Count a checksum-gate pass only for a real Mac render."""
    if not real_render:
        return load_rollout(runs_root)
    run_id = validate_run_id(run_id)
    state = load_rollout(runs_root)
    if run_id not in state["runs"]:
        state["runs"].append(run_id)
        state["checksum_gate_passes"] = len(state["runs"])
        path = rollout_path(runs_root)
        payload = (json.dumps(state, indent=1) + "\n").encode()
        exclusive_replace_bytes(path, payload, Path(runs_root).parent)
    return state


def _source_clips(manifest):
    return [Path(p) for p in manifest.get("source_clips") or []]


def is_source_clip(path, manifest):
    for clip in _source_clips(manifest):
        if same_file(path, clip):
            return True
    return False


def _symlink_target(link):
    raw = Path(os.readlink(link))
    if raw.is_absolute():
        return abspath(raw)
    return abspath(Path(link).parent / raw)


def live_symlink_targets(run_path, run_id=None):
    """Collect files and directories that a live symlink currently points at."""
    run_path = Path(run_path)
    targets = []
    for dirpath, dirnames, filenames in os.walk(run_path, followlinks=False):
        current = Path(dirpath)
        for name in list(dirnames) + list(filenames):
            link = current / name
            if not link.is_symlink():
                continue
            try:
                targets.append(_symlink_target(link))
            except OSError:
                continue
        dirnames[:] = [name for name in dirnames if not (current / name).is_symlink()]
    if run_id:
        scene = Path.home() / "scene" / run_id
        if scene.is_symlink():
            try:
                targets.append(_symlink_target(scene))
            except OSError:
                pass
    return targets


def pointed_by_live_symlink(path, targets):
    path_abs = abspath(path)
    for target in targets:
        if path_abs == target:
            return True
        try:
            path_abs.relative_to(target)
            return True
        except ValueError:
            continue
    return False


def _live_targets_covering(path, targets):
    path_abs = abspath(path)
    covering = []
    for target in targets:
        if path_abs == target:
            covering.append(target)
            continue
        try:
            path_abs.relative_to(target)
        except ValueError:
            continue
        covering.append(target)
    return covering


def generation_jpeg_held_only_by_data_link(path, targets):
    """True when the only live links covering this file are `data` directory links.

    A later stage symlinks `data` to the ingest directory. That link keeps the
    frames while a resume still needs them. It is not a reason to keep those
    JPEGs after a verified export. Any other live target still keeps the file.
    """
    covering = _live_targets_covering(path, targets)
    if not covering:
        return False
    return all(Path(target).name == "data" for target in covering)


def file_proof_is_current(run_path, relative, config=None, fetcher=None):
    try:
        reverify_file_proof(run_path, relative, config=config, fetcher=fetcher)
        return True
    except (DriveProofError, PathEscape, OSError, ValueError, FileNotFoundError):
        return False


def proof_is_current(run_path, config=None, fetcher=None):
    """True only when some export path has a live verified Drive copy."""
    try:
        manifest = load_manifest(run_path)
    except (OSError, ValueError, PathEscape, FileNotFoundError):
        return False
    paths = []
    for item in manifest.get("drive_proofs") or []:
        if item.get("path"):
            paths.append(item["path"])
    proof = manifest.get("drive_proof") or {}
    if proof.get("path") and proof["path"] not in paths:
        paths.append(proof["path"])
    return any(
        file_proof_is_current(run_path, relative, config=config, fetcher=fetcher)
        for relative in paths
    )


def _pid_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def runner_lock_held(run_path, config=None, now=None):
    """A lock counts only while the kernel lock is held, or the receipt is live."""
    lock = Path(run_path) / "runner.lock"
    if lock.is_symlink():
        return True
    if not lock.exists():
        return False
    cfg = config or load_config()
    now = _now(now)
    try:
        fd = os.open(str(lock), os.O_RDWR | os.O_NOFOLLOW)
    except OSError:
        return True
    held_by_kernel = False
    receipt = {}
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            held_by_kernel = True
        else:
            raw = os.read(fd, 65536).decode("utf-8", "replace")
            try:
                receipt = json.loads(raw) if raw.strip() else {}
            except ValueError:
                receipt = {}
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    if held_by_kernel:
        return True
    if receipt.get("state") != "held":
        return False
    if not _pid_alive(receipt.get("pid")):
        return False
    acquired = receipt.get("acquired_unix")
    try:
        age_h = _age_hours(acquired, now)
    except (TypeError, ValueError):
        return False
    ttl = float(cfg.get("ttl_runner_lock_hours") or 168)
    return age_h < ttl


def _generation_jpeg(relative):
    """True for an extracted JPEG stored under a generation workspace."""
    rel = str(relative).replace("\\", "/")
    if not (rel.startswith(".generations/") or "/.generations/" in f"/{rel}"):
        return False
    return Path(rel).suffix.lower() in {".jpg", ".jpeg"}


def pipeline_owned(relative):
    """True when the path sits in a directory the render pipeline writes."""
    parts = Path(relative).parts
    if not parts:
        return False
    head = parts[0]
    if head in PIPELINE_DIRS:
        return True
    if len(head) == 16 and all(ch in "0123456789abcdef" for ch in head):
        return True
    return False


def record_still_matches(path, entry):
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return False
    try:
        info = path.lstat()
    except OSError:
        return False
    recorded_hash = entry.get("sha256")
    if recorded_hash and path.is_file() and not path.is_symlink():
        try:
            return file_hashes(path)["sha256"] == recorded_hash
        except (OSError, PathEscape):
            return False
    size = entry.get("bytes")
    mtime = entry.get("mtime")
    if size is None or mtime is None:
        return False
    return info.st_size == int(size) and abs(info.st_mtime - float(mtime)) < 1e-3


def classify_action(
    entry,
    manifest,
    config,
    now,
    rollout,
    verified=False,
    locked=False,
    file_verified=False,
    failed_cleanup=False,
):
    rel = entry.get("path") or ""
    kind = retained_run_kind(rel) or entry.get("kind") or "intermediate"
    name = Path(rel).name
    age_h = _age_hours(entry.get("mtime"), now)
    age_d = _age_days(entry.get("mtime"), now)

    if (
        entry.get("origin") == "unknown"
        or kind == "secret"
        or is_secret_name(rel)
        or is_manifest_backup(rel)
        or rel == MANIFEST_NAME
        or name == MANIFEST_NAME
        or not pipeline_owned(rel)
    ):
        return "keep", "unknown, secret, or manifest file retained"

    if name in KEEP_NAMES:
        return "keep", "runner receipt retained"

    if kind in KEEP_KINDS or rel.startswith("releases/") or "/releases/" in f"/{rel}":
        return "keep", "published scene retained"

    if not manifest.get("encode_complete"):
        if not failed_cleanup:
            return "keep", "working file kept until a full encode finishes"
        if locked:
            return "keep", "runner.lock is present"
    elif not verified:
        return "keep", "working file kept until Drive proof re-verifies"

    if _generation_jpeg(rel) and kind == "frame":
        if locked:
            return "keep", "runner.lock is present"
        if manifest.get("encode_complete") and verified:
            return "delete", "extracted frame deleted after verified export"
        if failed_cleanup and age_h >= config["ttl_failed_scratch_hours"]:
            return "delete", "failed-run frame older than 24h"
        return "keep", "extracted frame kept"

    if kind not in RETAINED_KINDS and (
        rel.startswith(".generations/") or "/.generations/" in f"/{rel}"
    ):
        return "keep", "generation workspace retained"

    if locked and kind in SCRATCH_KINDS | CACHE_KINDS | RETAINED_KINDS | {"final"}:
        return "keep", "runner.lock is present"

    if kind == "stage_hash":
        if age_d >= config["ttl_stage_hashes_days"]:
            return "delete", "stage hash older than 30 days"
        return "keep", "stage hash retained for 30 days"

    if kind == "align_input":
        if age_h >= config["ttl_align_inputs_hours"]:
            return "delete", "alignment inputs older than 72h"
        return "keep", "alignment inputs retained for 72h"

    if kind == "final" or rel.startswith("export/"):
        if not file_verified:
            return "keep", "final video kept until its own Drive copy is verified"
        mode = config["final_video_delete_mode"]
        needed = config["final_video_rollout_renders_required"]
        passes = int(rollout.get("checksum_gate_passes") or 0)
        if mode != "auto" or passes < needed:
            return "report", "final video deletion is report-only for the rollout"
        return "delete", "Drive proof re-verified and rollout allows final-video delete"

    if kind in SCRATCH_KINDS:
        if not manifest.get("encode_complete"):
            if age_h >= config["ttl_failed_scratch_hours"]:
                return "delete", "failed-run scratch older than 24h"
            return "keep", "failed-run scratch retained for 24h"
        return "delete", "scratch deleted after a clean encode and verified export"

    if kind in CACHE_KINDS:
        if manifest.get("cache_intermediates") or not manifest.get("encode_complete"):
            if age_h >= config["ttl_cached_intermediates_hours"]:
                return "delete", "cached intermediate older than 72h"
            return "keep", "cached intermediate within 72h TTL"
        return "delete", "intermediate deleted after Drive proof"

    if kind in LOG_KINDS:
        if age_d >= config["ttl_logs_days"]:
            return "delete", "log older than 30 days"
        return "keep", "log retained for 30 days"

    return "keep", "unclassified file retained"


def _may_delete_data_linked_jpeg(path, run_path, manifest, live_targets, verified):
    if not verified or not manifest.get("encode_complete"):
        return False
    try:
        relative = str(Path(path).relative_to(run_path))
    except ValueError:
        return False
    if not _generation_jpeg(relative):
        return False
    return generation_jpeg_held_only_by_data_link(path, live_targets or [])


def safe_delete(path, run_path, manifest, live_targets=None, verified=False):
    path = Path(path)
    run_path = Path(run_path)
    if is_source_clip(path, manifest):
        raise CleanupError(f"refusing to delete source clip: {path}")
    if is_protected(path, extra=_source_clips(manifest)):
        raise CleanupError(f"refusing to delete protected path: {path}")
    contain_path(path, run_path, allow_leaf_symlink=True)
    if live_targets and pointed_by_live_symlink(path, live_targets) and not path.is_symlink():
        if not _may_delete_data_linked_jpeg(
            path, run_path, manifest, live_targets, verified
        ):
            raise CleanupError(f"refusing to delete live symlink target: {path}")
    if path.is_dir() and not path.is_symlink():
        raise CleanupError(f"refusing to recursively delete directory: {path}")
    unlink_contained(path, run_path, allow_leaf_symlink=True)


def _authorize_root(runs_root, config=None, env=None):
    runs_root = Path(runs_root)
    refuse_bot_box_root(runs_root, config=config)
    refuse_symlink(runs_root, "runs root")
    return authorize_runs_root(runs_root, config=config, env=env)


def plan_run(
    run_path,
    config=None,
    now=None,
    rollout=None,
    runs_root=None,
    fetcher=None,
    failed_cleanup=False,
    locked=None,
):
    cfg = config or load_config()
    run_path = Path(run_path)
    refuse_bot_box_root(run_path, config=cfg)
    if run_path.is_symlink():
        raise PathEscape(f"run directory must not be a symlink: {run_path}")
    if runs_root is not None:
        contain_run(runs_root, run_path.name)
    contain_path(run_path, run_path.parent)
    manifest = load_manifest(run_path)
    now = _now(now)
    rollout = rollout or {"checksum_gate_passes": 0, "runs": []}
    verified = proof_is_current(run_path, config=cfg, fetcher=fetcher)
    if locked is None:
        locked = runner_lock_held(run_path, config=cfg, now=now)
    live_targets = live_symlink_targets(run_path, manifest.get("run_id"))
    actions = []
    for entry in manifest.get("files") or []:
        rel = entry["path"]
        path = run_path / rel
        file_verified = False
        if (entry.get("kind") == "final") or str(rel).startswith("export/"):
            file_verified = file_proof_is_current(
                run_path, rel, config=cfg, fetcher=fetcher
            )
        action, reason = classify_action(
            entry,
            manifest,
            cfg,
            now,
            rollout,
            verified=verified,
            locked=locked,
            file_verified=file_verified,
            failed_cleanup=failed_cleanup,
        )
        try:
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise PathEscape(f"manifest path escapes work root: {rel}")
            contain_path(path, run_path, allow_leaf_symlink=True)
            if is_source_clip(path, manifest):
                action, reason = "keep", "source TeslaCam clip"
            elif pointed_by_live_symlink(path, live_targets) and not path.is_symlink():
                if not (
                    action == "delete"
                    and _may_delete_data_linked_jpeg(
                        path, run_path, manifest, live_targets, verified
                    )
                ):
                    action, reason = "keep", "live symlink target retained"
        except PathEscape as exc:
            action, reason = "refuse", str(exc)
        actions.append(
            {
                "path": rel,
                "kind": entry.get("kind"),
                "action": action,
                "reason": reason,
                "bytes": entry.get("bytes") or 0,
            }
        )
    if (
        manifest.get("cache_intermediates")
        and not locked
        and manifest.get("encode_complete")
        and verified
    ):
        actions = _apply_lru(actions, cfg)
    return {
        "run_id": manifest["run_id"],
        "run_path": str(run_path),
        "actions": actions,
        "live_targets": [str(t) for t in live_targets],
        "verified": verified,
    }


def _apply_lru(actions, config):
    cap = int(config["cached_intermediates_lru_gb"] * (1024 ** 3))
    cached = [
        item
        for item in actions
        if item["kind"] in CACHE_KINDS and item["action"] == "keep"
    ]
    total = sum(item["bytes"] for item in cached)
    if total <= cap:
        return actions
    overflow = total - cap
    for item in cached:
        if overflow <= 0:
            break
        item["action"] = "delete"
        item["reason"] = "cached intermediates exceed 10 GB LRU cap"
        overflow -= item["bytes"]
    return actions


def _fd_holds_flock(fd, ino):
    """True only when this descriptor still holds the flock. None if unknown."""
    info = Path(f"/proc/self/fdinfo/{fd}")
    try:
        text = info.read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("lock:") and "FLOCK" in line and f":{ino} " in line:
            return True
    return False


def _lock_path_is_free(path):
    """True when a child process can take runner.lock right now."""
    pid = os.fork()
    if pid == 0:
        try:
            fd = os.open(str(path), os.O_RDWR | os.O_NOFOLLOW)
        except OSError:
            os._exit(2)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os._exit(1)
            fcntl.flock(fd, fcntl.LOCK_UN)
            os._exit(0)
        finally:
            os.close(fd)
    _pid, status = os.waitpid(pid, 0)
    return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def _cleanup_owns_runner_lock(owner):
    """True only while cleanup's own fd still holds the same runner.lock inode."""
    if owner is None:
        return False
    path = owner["path"]
    try:
        path_stat = os.lstat(path)
        fd_stat = os.fstat(owner["fd"])
    except OSError:
        return False
    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISREG(path_stat.st_mode):
        return False
    if (path_stat.st_dev, path_stat.st_ino) != (owner["dev"], owner["ino"]):
        return False
    if (fd_stat.st_dev, fd_stat.st_ino) != (owner["dev"], owner["ino"]):
        return False
    held = _fd_holds_flock(owner["fd"], owner["ino"])
    if held is not None:
        return held
    if _lock_path_is_free(path):
        return False
    try:
        fcntl.flock(owner["fd"], fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError:
        return False
    return True


def apply_plan(plan, apply=False, lock_owner=None):
    run_path = Path(plan["run_path"])
    if run_path.is_symlink():
        raise PathEscape(f"run directory must not be a symlink: {run_path}")
    manifest = load_manifest(run_path)
    live_targets = live_symlink_targets(run_path, manifest.get("run_id"))
    verified = bool(plan.get("verified"))
    deleted = []
    reported = []
    kept = []
    refused = []
    failures = []
    lock_lost = False
    require_lock = lock_owner is not None
    for item in plan["actions"]:
        path = run_path / item["path"]
        item_path = item["path"]
        if item["action"] == "keep":
            kept.append(item)
            continue
        if item["action"] == "report":
            reported.append(item)
            continue
        if item["action"] == "refuse":
            refused.append(item)
            continue
        if item["action"] != "delete":
            kept.append(item)
            continue
        if not apply:
            reported.append(dict(item, action="dry-run"))
            continue
        if require_lock and (lock_lost or not _cleanup_owns_runner_lock(lock_owner)):
            lock_lost = True
            kept.append(dict(item, action="keep", reason="runner.lock was released"))
            continue
        try:
            if Path(item["path"]).is_absolute() or ".." in Path(item["path"]).parts:
                raise PathEscape(f"manifest path escapes work root: {item['path']}")
            if path.exists() or path.is_symlink():
                entry = next(
                    (
                        item
                        for item in manifest.get("files") or []
                        if item.get("path") == item_path
                    ),
                    None,
                )
                if entry is None or not record_still_matches(path, entry):
                    raise CleanupError(
                        f"refusing to delete changed file: {item['path']}"
                    )
                if require_lock and not _cleanup_owns_runner_lock(lock_owner):
                    lock_lost = True
                    kept.append(dict(item, action="keep", reason="runner.lock was released"))
                    continue
                safe_delete(
                    path,
                    run_path,
                    manifest,
                    live_targets=live_targets,
                    verified=verified,
                )
            deleted.append(item)
        except (OSError, PathEscape, CleanupError) as exc:
            failures.append(dict(item, error=str(exc)))
    if apply:
        refresh_manifest(run_path)
    result = {
        "apply": apply,
        "deleted": deleted,
        "reported": reported,
        "kept": kept,
        "refused": refused,
        "failures": failures,
    }
    if failures:
        result["ok"] = False
    else:
        result["ok"] = True
    return result


def iter_run_dirs(runs_root):
    runs_root = Path(runs_root)
    refuse_bot_box_root(runs_root)
    refuse_symlink(runs_root, "runs root")
    if not runs_root.is_dir():
        return
    for child in sorted(runs_root.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_symlink():
            continue
        try:
            validate_run_id(child.name)
            contain_run(runs_root, child.name)
        except (ValueError, PathEscape):
            continue
        if (child / MANIFEST_NAME).is_file():
            yield child


def _hold_runner_lock(run_path):
    """Take runner.lock for one cleanup pass. None when a runner already holds it."""
    run_dir = str(Path(__file__).resolve().parents[1] / "run")
    if run_dir not in sys.path:
        sys.path.insert(0, run_dir)
    from transactions import lock

    lease = lock(
        Path(run_path) / "runner.lock",
        False,
        {"pid": os.getpid()},
        drive=Path(run_path).name,
    )
    try:
        handle = lease.__enter__()
    except BlockingIOError:
        return None
    fd = handle.fileno()
    held = os.fstat(fd)
    owner = {
        "fd": fd,
        "dev": held.st_dev,
        "ino": held.st_ino,
        "path": Path(run_path) / "runner.lock",
    }
    return lease, owner


def cleanup(
    runs_root=None,
    run_id=None,
    apply=False,
    config=None,
    now=None,
    env=None,
    fetcher=None,
    failed=False,
):
    cfg = config or load_config()
    if runs_root is None:
        runs_root = default_runs_root(config=cfg, env=env)
    else:
        runs_root = _authorize_root(runs_root, config=cfg, env=env)
    rollout = verified_rollout(runs_root, config=cfg, fetcher=fetcher)
    targets = []
    if run_id:
        targets = [contain_run(runs_root, run_id)]
    else:
        targets = list(iter_run_dirs(runs_root))
    reports = []
    ok = True
    for run_path in targets:
        if run_path.is_symlink():
            raise PathEscape(f"run directory must not be a symlink: {run_path}")
        if not (run_path / MANIFEST_NAME).is_file():
            continue
        if failed and load_manifest(run_path).get("encode_complete"):
            continue
        held_lock = _hold_runner_lock(run_path)
        if held_lock is None:
            plan = plan_run(
                run_path,
                config=cfg,
                now=now,
                rollout=rollout,
                runs_root=runs_root,
                fetcher=fetcher,
                failed_cleanup=failed,
            )
            result = apply_plan(plan, apply=False)
        else:
            lease, owner = held_lock
            try:
                plan = plan_run(
                    run_path,
                    config=cfg,
                    now=now,
                    rollout=rollout,
                    runs_root=runs_root,
                    fetcher=fetcher,
                    failed_cleanup=failed,
                    locked=False,
                )
                result = apply_plan(plan, apply=apply, lock_owner=owner)
            finally:
                lease.__exit__(None, None, None)
        result["run_id"] = plan["run_id"]
        reports.append(result)
        if not result["ok"] or result["refused"]:
            ok = False
    weights = report_model_weights(cfg, now=now)
    return {
        "ok": ok,
        "apply": apply,
        "failed": failed,
        "runs": reports,
        "model_weights": weights,
    }


def prune_expired_failed_scratch(runs_root, apply=False, config=None, now=None, env=None):
    """Report failed-run scratch. Disk pressure never deletes it."""
    apply = False
    cfg = config or load_config()
    runs_root = _authorize_root(runs_root, config=cfg, env=env)
    now = _now(now)
    reports = []
    for run_path in iter_run_dirs(runs_root):
        manifest = load_manifest(run_path)
        if manifest.get("status") != "failed":
            continue
        plan = plan_run(run_path, config=cfg, now=now, runs_root=runs_root)
        plan["actions"] = [
            item
            for item in plan["actions"]
            if item["kind"] in SCRATCH_KINDS or item["kind"] == "align_input"
        ]
        reports.append(apply_plan(plan, apply=apply))
    return reports


def report_model_weights(config=None, now=None, weights_root=None):
    """Weights live outside the work root, so this only reports. Size cap is unset."""
    cfg = config or load_config()
    now = _now(now)
    report = {
        "ttl_days": cfg["ttl_model_weights_days"],
        "size_cap_bytes": cfg["model_weight_size_cap_bytes"],
        "action": "report",
        "reason": "model weights sit outside the work root; size cap is unset",
        "candidates": [],
    }
    if weights_root is None:
        return report
    root = Path(weights_root)
    if not root.exists() or root.is_symlink():
        return report
    ttl = cfg["ttl_model_weights_days"]
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [name for name in dirnames if not (Path(dirpath) / name).is_symlink()]
        for name in filenames:
            path = Path(dirpath) / name
            try:
                age = _age_days(path.stat().st_mtime, now)
            except OSError:
                continue
            if age >= ttl:
                report["candidates"].append({"path": str(path), "age_days": age})
    return report
