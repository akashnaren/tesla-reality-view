"""Path guards for the render work root. Deletion never follows a symlink out."""

import os
from pathlib import Path

from pipeline.storage.config import expand_user_path, load_config, work_root


class PathEscape(ValueError):
    """A path resolved outside the allowed work root."""


def _is_relative_to(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolved_root(root):
    root = Path(root)
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def is_under(path, root):
    path = Path(path)
    root = Path(root).resolve()
    if path.is_symlink():
        parent = path.parent.resolve()
        return _is_relative_to(parent, root) or parent == root
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return _is_relative_to(resolved, root) or resolved == root


def assert_inside_work_root(path, root):
    """Refuse a path whose real location is outside the work root.

    A symlink is allowed only when the link inode itself lives inside the root.
    The target is not followed for the containment check of the link, so a later
    unlink removes the link and never the target.
    """
    path = Path(path)
    root_r = resolved_root(root)
    if path.is_symlink():
        parent = path.parent.resolve()
        if not (_is_relative_to(parent, root_r) or parent == root_r):
            raise PathEscape(f"symlink escapes work root: {path}")
        return path
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise PathEscape(f"unreadable path: {path}") from exc
    if not (_is_relative_to(resolved, root_r) or resolved == root_r):
        raise PathEscape(f"path escapes work root: {path} -> {resolved}")
    return resolved


def protected_prefixes(config=None, extra=None):
    cfg = config or load_config()
    prefixes = [expand_user_path(p).resolve() for p in cfg["never_delete_user_dirs"]]
    prefixes.extend(Path(p) for p in cfg["bot_box_prefixes"])
    if extra:
        prefixes.extend(Path(p).resolve() for p in extra)
    return prefixes


def is_protected(path, config=None, extra=None):
    path = Path(path)
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    for prefix in protected_prefixes(config=config, extra=extra):
        if resolved == prefix or _is_relative_to(resolved, prefix):
            return True
        if path == prefix or _is_relative_to(path, prefix):
            return True
    return False


def refuse_bot_box_root(root, config=None):
    cfg = config or load_config()
    raw = Path(root).expanduser()
    resolved = raw.resolve()
    candidates = {raw, resolved, Path(os.path.abspath(str(raw)))}
    for prefix in cfg["bot_box_prefixes"]:
        prefix_path = Path(prefix)
        prefixes = {prefix_path}
        try:
            prefixes.add(prefix_path.resolve())
        except OSError:
            pass
        for candidate in candidates:
            for prefix_candidate in prefixes:
                if candidate == prefix_candidate or _is_relative_to(
                    candidate, prefix_candidate
                ):
                    raise PathEscape(
                        f"render work root must not live on the bot box: {raw}"
                    )


def default_runs_root(config=None, env=None):
    root = work_root(config=config, env=env)
    refuse_bot_box_root(root, config=config)
    return root


def run_dir(run_id, config=None, env=None, root=None):
    if not run_id or "/" in run_id or run_id in {".", ".."}:
        raise ValueError(f"invalid run_id: {run_id!r}")
    base = Path(root) if root is not None else default_runs_root(config=config, env=env)
    refuse_bot_box_root(base, config=config)
    path = base / run_id
    return path


def same_file(a, b):
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return os.path.normpath(str(a)) == os.path.normpath(str(b))
