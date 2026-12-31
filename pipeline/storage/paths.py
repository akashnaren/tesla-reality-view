"""Path guards for the render work root. Fail closed: no `..`, no symlinks."""

import contextlib
import os
import re
import secrets
import stat
import tempfile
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
        if not _is_tmp_runs_root(root):
            raise PathEscape(
                "RS_STORAGE_TEST=1 accepts only a temporary work root"
            )
        return root
    raise PathEscape(
        "non-default work root requires RS_STORAGE_TEST=1 (unit tests only)"
    )


def _is_tmp_runs_root(root):
    """True when root is inside the process temp directory. `/` is never allowed."""
    root_abs = abspath(root)
    if root_abs == Path("/"):
        return False
    tmp = abspath(tempfile.gettempdir())
    return root_abs == tmp or _is_relative_to(root_abs, tmp)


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


def _raise_open_error(exc, path):
    if isinstance(exc, FileNotFoundError):
        raise exc
    raise PathEscape(f"refusing unsafe path {path}: {exc}") from exc


PIPELINE_SHARED_NAMES = frozenset({"data", "inventory.json"})


def contain_lexical(path, root):
    """Lexical containment only. Symlink policy is applied by the caller."""
    root = Path(root)
    path = Path(path)
    if ".." in path.parts:
        raise PathEscape(f"path contains '..': {path}")
    refuse_symlink(root, "work root")
    root_abs = abspath(root)
    path_abs = abspath(path)
    if path_abs != root_abs and not _is_relative_to(path_abs, root_abs):
        raise PathEscape(f"path escapes work root: {path}")
    return path_abs


def containment_roots(root):
    """Write root plus the run and .generations dirs that hold shared stage links."""
    root_abs = abspath(root)
    roots = [root_abs]
    if root_abs.parent.name == ".generations":
        roots.append(root_abs.parent)
        roots.append(root_abs.parent.parent)
    else:
        generations = root_abs / ".generations"
        if generations.is_dir() and not generations.is_symlink():
            roots.append(abspath(generations))
    return roots


def _inside_any(path, roots):
    path_abs = abspath(path)
    for root in roots:
        root_abs = abspath(root)
        if path_abs == root_abs or _is_relative_to(path_abs, root_abs):
            return True
    return False


def verified_pipeline_symlink(link, write_root):
    """Return the resolved target of a begin()-created data/inventory link.

    The link must sit at the generation root, keep the same basename, and
    resolve to a real file or directory inside the run or .generations tree.
    Any other symlink stays refused.
    """
    link = Path(link)
    write_root = abspath(write_root)
    if link.name not in PIPELINE_SHARED_NAMES:
        return None
    if abspath(link.parent) != write_root:
        return None
    if not link.is_symlink():
        return None
    try:
        target = link.resolve(strict=True)
    except OSError:
        return None
    if target.name != link.name:
        return None
    if not _inside_any(target, containment_roots(write_root)):
        return None
    if target.is_symlink():
        return None
    if link.name == "data" and not target.is_dir():
        return None
    if link.name == "inventory.json" and not target.is_file():
        return None
    return target


def _open_contained_directory(target, roots):
    target_abs = abspath(target)
    for root in roots:
        root_abs = abspath(root)
        if target_abs != root_abs and not _is_relative_to(target_abs, root_abs):
            continue
        refuse_symlink(root_abs, "contained root")
        dir_fd = _open_dir_nofollow(root_abs)
        try:
            if target_abs == root_abs:
                return dir_fd
            for part in target_abs.relative_to(root_abs).parts:
                next_fd = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=dir_fd,
                )
                os.close(dir_fd)
                dir_fd = next_fd
            held = dir_fd
            dir_fd = None
            return held
        except OSError as exc:
            if dir_fd is not None:
                os.close(dir_fd)
            _raise_open_error(exc, target)
    raise PathEscape(f"pipeline link target escapes contained roots: {target}")


def _open_child_directory(dir_fd, part, logical, write_root):
    try:
        st = os.stat(part, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        raise
    if stat.S_ISLNK(st.st_mode):
        target = verified_pipeline_symlink(logical, write_root)
        if target is None or logical.name != "data":
            raise PathEscape(f"symlink component refused: {logical}")
        return _open_contained_directory(target, containment_roots(write_root))
    if not stat.S_ISDIR(st.st_mode):
        raise PathEscape(f"not a directory: {logical}")
    return os.open(
        part,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        dir_fd=dir_fd,
    )


def open_parent_nofollow(path, root):
    """Open the parent directory of path by walking from root with O_NOFOLLOW.

    Returns (dir_fd, leaf_name). The caller must close dir_fd. Later openat and
    renameat calls stay on this directory inode if the path is swapped.
    A verified begin() `data/` symlink may be followed; other symlinks are refused.
    """
    path = Path(path)
    root = Path(root)
    contain_lexical(path, root)
    root_abs = abspath(root)
    path_abs = abspath(path)
    rel = path_abs.relative_to(root_abs)
    parts = rel.parts
    if not parts:
        raise PathEscape(f"path has no leaf under work root: {path}")
    dir_fd = _open_dir_nofollow(root_abs)
    logical = root_abs
    try:
        for part in parts[:-1]:
            logical = logical / part
            next_fd = _open_child_directory(dir_fd, part, logical, root_abs)
            os.close(dir_fd)
            dir_fd = next_fd
    except OSError as exc:
        os.close(dir_fd)
        _raise_open_error(exc, path)
    except Exception:
        os.close(dir_fd)
        raise
    return dir_fd, parts[-1]


def _replace_verified_inventory_link(dir_fd, name, dest, root):
    st = _lstat_at(dir_fd, name)
    if st is None or not stat.S_ISLNK(st.st_mode):
        return
    if verified_pipeline_symlink(dest, root) is None or Path(dest).name != "inventory.json":
        raise PathEscape(f"symlink refused: {dest}")
    os.unlink(name, dir_fd=dir_fd)


def _lstat_at(dir_fd, name):
    try:
        return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _refuse_unsafe_leaf(st, path, *, allow_missing=True):
    if st is None:
        if allow_missing:
            return
        raise PathEscape(f"missing file refused: {path}")
    if stat.S_ISLNK(st.st_mode):
        raise PathEscape(f"symlink refused: {path}")
    if stat.S_ISDIR(st.st_mode):
        raise PathEscape(f"directory refused: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise PathEscape(f"non-regular file refused: {path}")


def _refuse_multiply_linked(st, path):
    if st is not None and st.st_nlink != 1:
        raise PathEscape(f"multiply linked file refused: {path}")


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]
    os.fsync(fd)


def exclusive_replace_bytes(dest, data, root):
    """Write a new inode in the checked directory, then replace the dest name.

    Creates the temp file and renames it with dir_fd, so a swapped parent path
    cannot redirect the write. Never opens an existing destination inode.
    A hard-linked dest name is replaced; the other inode is left unchanged.
    A symlink dest is refused, except a verified begin() inventory.json link,
    which is replaced by a new inode without writing the previous generation.
    """
    dest = Path(dest)
    root = Path(root)
    dir_fd, name = open_parent_nofollow(dest, root)
    tmp_name = f".{name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = None
    try:
        _replace_verified_inventory_link(dir_fd, name, dest, root)
        _refuse_unsafe_leaf(_lstat_at(dir_fd, name), dest)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
        _write_all(fd, data)
        os.close(fd)
        fd = None
        os.rename(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.fsync(dir_fd)
    except Exception:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)
    # manifest imports this module, so the writer hook is loaded after the write.
    from pipeline.storage.manifest import record_written

    record_written(dest)
    return dest


def exclusive_replace_copy(src, dest, root):
    src = Path(src)
    if src.is_symlink() or not src.is_file():
        raise PathEscape(f"copy source must be a real file: {src}")
    src_fd = os.open(str(src), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        source_stat = os.fstat(src_fd)
        chunks = []
        while True:
            chunk = os.read(src_fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(src_fd)
    exclusive_replace_bytes(dest, b"".join(chunks), root)
    os.chmod(dest, stat.S_IMODE(source_stat.st_mode), follow_symlinks=False)
    os.utime(
        dest,
        ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns),
        follow_symlinks=False,
    )
    return dest


def safe_write_bytes(dest, data, root):
    """One content-write helper: exclusive new inode, refuse symlink dest."""
    return exclusive_replace_bytes(dest, data, root)


def safe_write_text(dest, text, root, encoding="utf-8"):
    return safe_write_bytes(dest, text.encode(encoding), root)


def safe_read_bytes(path, root):
    """Read a regular file without following a symlink or a swapped parent."""
    path = Path(path)
    dir_fd, name = open_parent_nofollow(path, root)
    fd = None
    try:
        st = _lstat_at(dir_fd, name)
        _refuse_unsafe_leaf(st, path, allow_missing=False)
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
        opened = os.fstat(fd)
        _refuse_unsafe_leaf(opened, path, allow_missing=False)
        chunks = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        _raise_open_error(exc, path)
    finally:
        if fd is not None:
            os.close(fd)
        os.close(dir_fd)


def safe_read_text(path, root, encoding="utf-8", errors="strict"):
    return safe_read_bytes(path, root).decode(encoding, errors)


def safe_mkdir(path, root):
    """Create path as a real directory. Refuse a symlink at any component.

    A verified begin() `data/` symlink may be followed into the shared directory.
    """
    path = Path(path)
    root = Path(root)
    root_abs = abspath(root)
    path_abs = abspath(path)
    if path_abs != root_abs:
        contain_lexical(path.parent, root)
    if path_abs == root_abs:
        refuse_symlink(root_abs, "work root")
        if not root_abs.exists():
            root_abs.mkdir(parents=True, exist_ok=True)
        refuse_symlink(root_abs, "work root")
        return path_abs
    contain_lexical(path, root)
    parts = path_abs.relative_to(root_abs).parts
    dir_fd = _open_dir_nofollow(root_abs)
    logical = root_abs
    try:
        for part in parts:
            logical = logical / part
            try:
                next_fd = _open_child_directory(dir_fd, part, logical, root_abs)
            except FileNotFoundError:
                os.mkdir(part, 0o700, dir_fd=dir_fd)
                next_fd = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=dir_fd,
                )
            except OSError as exc:
                _raise_open_error(exc, path)
            os.close(dir_fd)
            dir_fd = next_fd
    finally:
        os.close(dir_fd)
    return path_abs


def _open_regular_at(dir_fd, name, flags, path, mode=0o600):
    try:
        fd = os.open(name, flags | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
    except OSError as exc:
        _raise_open_error(exc, path)
    try:
        st = os.fstat(fd)
        _refuse_unsafe_leaf(st, path, allow_missing=False)
        _refuse_multiply_linked(st, path)
    except Exception:
        os.close(fd)
        raise
    return fd


def safe_open_lock(path, root):
    """Open a lock file in place. Refuse a symlink or a multiply linked inode.

    The lock inode is kept: flock is held on this descriptor. The receipt write
    must not follow a link or share an inode with a file outside the run.
    """
    path = Path(path)
    dir_fd, name = open_parent_nofollow(path, root)
    try:
        st = _lstat_at(dir_fd, name)
        if st is not None:
            _refuse_unsafe_leaf(st, path, allow_missing=False)
            _refuse_multiply_linked(st, path)
            flags = os.O_RDWR
        else:
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
        try:
            return _open_regular_at(dir_fd, name, flags, path)
        except PathEscape:
            if st is not None:
                raise
            st = _lstat_at(dir_fd, name)
            _refuse_unsafe_leaf(st, path, allow_missing=False)
            _refuse_multiply_linked(st, path)
            return _open_regular_at(dir_fd, name, os.O_RDWR, path)
    finally:
        os.close(dir_fd)


@contextlib.contextmanager
def safe_append(path, root):
    """Append to a run file. Refuse a symlink or a multiply linked inode."""
    path = Path(path)
    dir_fd, name = open_parent_nofollow(path, root)
    fd = None
    try:
        st = _lstat_at(dir_fd, name)
        if st is None:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND
        else:
            _refuse_unsafe_leaf(st, path, allow_missing=False)
            _refuse_multiply_linked(st, path)
            flags = os.O_WRONLY | os.O_APPEND
        fd = _open_regular_at(dir_fd, name, flags, path)
        with os.fdopen(fd, "a") as handle:
            fd = None
            yield handle
        from pipeline.storage.manifest import record_written

        record_written(path)
    finally:
        if fd is not None:
            os.close(fd)
        os.close(dir_fd)


@contextlib.contextmanager
def safe_open_write(path, root):
    """Write a new inode, then replace the dest name when the writer finishes."""
    path = Path(path)
    dir_fd, name = open_parent_nofollow(path, root)
    tmp_name = f".{name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = None
    try:
        _replace_verified_inventory_link(dir_fd, name, path, root)
        _refuse_unsafe_leaf(_lstat_at(dir_fd, name), path)
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=dir_fd,
        )
        with os.fdopen(fd, "wb") as handle:
            fd = None
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.fsync(dir_fd)
        from pipeline.storage.manifest import record_written

        record_written(path)
    except Exception:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def write_root_for(path):
    """Prefer RS when the path sits in the stage workspace, else the parent dir."""
    path_abs = abspath(path)
    rs = os.environ.get("RS")
    if rs:
        root = abspath(rs)
        if path_abs == root or _is_relative_to(path_abs, root):
            return root
    return path_abs.parent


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


def iter_mp4_for_fingerprint(root):
    """Match the old fingerprint walk: include a symlink whose name ends in .mp4.

    Directory symlinks are still not followed. Deletion and disk accounting keep
    using iter_files_nofollow, which skips symlink files.
    """
    root = Path(root)
    if not root.exists():
        return
    if root.is_symlink() or root.is_file():
        if root.suffix.lower() == ".mp4" and root.is_file():
            yield root
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [
            name for name in dirnames if not (current / name).is_symlink()
        ]
        for name in filenames:
            path = current / name
            if path.suffix.lower() != ".mp4":
                continue
            if path.is_symlink() or path.is_file():
                yield path
