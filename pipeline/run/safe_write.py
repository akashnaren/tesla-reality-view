"""Run-path writes that refuse symlinks and do not write through a shared inode."""

import os
from pathlib import Path

from pipeline.storage.paths import (
    exclusive_replace_copy,
    safe_mkdir,
    safe_open_write,
    write_root_for,
)


def _abs(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return Path.cwd() / path


def safe_copy(src, dest):
    dest = _abs(dest)
    src = _abs(src)
    root = write_root_for(dest)
    safe_mkdir(dest.parent, root)
    return exclusive_replace_copy(src, dest, root)


def safe_binary_write(dest):
    dest = _abs(dest)
    root = write_root_for(dest)
    safe_mkdir(dest.parent, root)
    return safe_open_write(dest, root)


def stage_root():
    return Path(os.environ.get("RS", Path.cwd()))
