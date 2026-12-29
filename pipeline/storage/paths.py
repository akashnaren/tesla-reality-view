"""Path guards for the render work root. Fail closed: no `..`, no symlinks."""

import os
import re
import secrets
from pathlib import Path

from pipeline.storage.config import expand_user_path, load_config, work_root

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
STORAGE_TEST_ENV = "RS_STORAGE_TEST"


class PathEscape(ValueError):
    """A path resolved outside the allowed work root."""


def _is_relative_to(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def abspath(path):
    """Absolute path that does not follow symlinks."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def validate_run_id(run_id):
    text = "" if run_id is None else str(run_id)
    if not RUN_ID_RE.fullmatch(text):
        raise ValueError(f"invalid run_id: {run_id!r}")
    if ".." in text or "/" in text or "\\" in text:
        raise ValueError(f"invalid run_id: {run_id!r}")
    return text


def storage_test_enabled(env=None):
    env = os.environ if env is None else env
    return str(env.get(STORAGE_TEST_ENV, "")).strip().lower() in {"1", "true", "yes"}


def refuse_symlink(path, label="path"):
    path = Path(path)
    if path.is_symlink():
        raise PathEscape(f"{label} must not be a symlink: {path}")
    return path


def contain_path(path, root, *, allow_leaf_symlink=False):
    """Shared containment check for every run path.

    Uses lexical absolute paths. Refuses `..`, a symlink root, and any symlink
    component. A leaf file symlink is allowed only when the caller will unlink
    the link itself and never follow it.
    """
    root = Path(root)
    path = Path(path)
    if ".." in path.parts:
        raise PathEscape(f"path contains '..': {path}")
    refuse_symlink(root, "work root")
    root_abs = abspath(root)
    path_abs = abspath(path)
    if path_abs != root_abs and not _is_relative_to(path_abs, root_abs):
        raise PathEscape(f"path escapes work root: {path}")
    current = root_abs
    if path_abs == root_abs:
        return path_abs
    for part in path_abs.relative_to(root_abs).parts:
        current = current / part
        if current.is_symlink():
            if allow_leaf_symlink and current == path_abs:
                return current
            raise PathEscape(f"symlink component refused: {current}")
    return path_abs


def contain_run(runs_root, run_id):
    """Return runs/<run_id> after validating the id and refusing a symlink run dir."""
    run_id = validate_run_id(run_id)
    runs_root = Path(runs_root)
    refuse_bot_box_root(runs_root)
    refuse_symlink(runs_root, "runs root")
    path = runs_root / run_id
    if path.is_symlink():
        raise PathEscape(f"run directory must not be a symlink: {path}")
    if path.exists():
        contain_path(path, runs_root)
        if not path.is_dir():
            raise PathEscape(f"run path is not a directory: {path}")
    return path


def authorize_runs_root(root, config=None, env=None):
    """Allow the default Mac cache root, or a temp override only for unit tests."""
    cfg = config or load_config()
    env = os.environ if env is None else env
    root = Path(root)
    refuse_bot_box_root(root, config=cfg)
    refuse_symlink(root, "runs root")
    default = expand_user_path(cfg["work_root"])
    if abspath(root) == abspath(default):
        return root
    if storage_test_enabled(env):
        return root
    raise PathEscape(
        "non-default work root requires RS_STORAGE_TEST=1 (unit tests only)"
    )


def resolved_root(root):
    root = Path(root)
    refuse_symlink(root, "work root")
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
    refuse_symlink(root, "work root")
    return abspath(root)


def is_under(path, root):
    try:
        contain_path(path, root, allow_leaf_symlink=True)
        return True
    except (PathEscape, ValueError, OSError):
        return False


def assert_inside_work_root(path, root, *, allow_leaf_symlink=False):
    return contain_path(path, root, allow_leaf_symlink=allow_leaf_symlink)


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
    return authorize_runs_root(root, config=config, env=env)


def run_dir(run_id, config=None, env=None, root=None):
    base = Path(root) if root is not None else default_runs_root(config=config, env=env)
    if root is not None:
        authorize_runs_root(base, config=config, env=env)
    return contain_run(base, run_id)


def same_file(a, b):
    try:
        sa = Path(a).stat()
        sb = Path(b).stat()
        return (sa.st_ino, sa.st_dev) == (sb.st_ino, sb.st_dev)
    except OSError:
        try:
            return Path(a).resolve() == Path(b).resolve()
        except OSError:
            return os.path.normpath(str(a)) == os.path.normpath(str(b))


def _open_dir_nofollow(path):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    return os.open(str(path), flags)


def exclusive_replace_bytes(dest, data, root):
    """Write a new inode in the checked directory, then replace the dest name.

    Never opens an existing destination inode, so a hard link or a swapped
    symlink cannot redirect the write.
    """
    dest = Path(dest)
    root = Path(root)
    contain_path(dest.parent, root)
    refuse_symlink(dest.parent, "destination directory")
    if dest.exists() and dest.is_dir() and not dest.is_symlink():
        raise PathEscape(f"refusing to replace a directory: {dest}")
    tmp_name = f".{dest.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    tmp = dest.parent / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise
    os.close(fd)
    contain_path(dest.parent, root)
    refuse_symlink(dest.parent, "destination directory")
    os.replace(str(tmp), str(dest))
    return dest


def exclusive_replace_copy(src, dest, root):
    src = Path(src)
    if src.is_symlink() or not src.is_file():
        raise PathEscape(f"copy source must be a real file: {src}")
    return exclusive_replace_bytes(dest, src.read_bytes(), root)


def unlink_contained(path, root, *, allow_leaf_symlink=True):
    """Unlink one name after opening every parent with O_NOFOLLOW."""
    path = Path(path)
    root = Path(root)
    contain_path(path, root, allow_leaf_symlink=allow_leaf_symlink)
    root_abs = abspath(root)
    path_abs = abspath(path)
    rel = path_abs.relative_to(root_abs)
    parts = rel.parts
    if not parts:
        raise PathEscape(f"refusing to unlink the work root: {path}")
    dir_fd = _open_dir_nofollow(root_abs)
    try:
        for part in parts[:-1]:
            next_fd = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=dir_fd,
            )
            os.close(dir_fd)
            dir_fd = next_fd
        os.unlink(parts[-1], dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def iter_files_nofollow(root, suffix=None):
    root = Path(root)
    if not root.exists() or root.is_symlink():
        return
    if root.is_file():
        if suffix is None or root.suffix.lower() == suffix:
            yield root
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [
            name for name in dirnames if not (current / name).is_symlink()
        ]
        for name in filenames:
            path = current / name
            if path.is_symlink():
                continue
            if suffix is None or path.suffix.lower() == suffix:
                yield path
