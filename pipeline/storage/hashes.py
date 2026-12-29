"""Local file hashes for export and Drive proof."""

import hashlib
import os
from pathlib import Path

from pipeline.storage.paths import PathEscape


def file_hashes(path):
    path = Path(path)
    if path.is_symlink():
        raise PathEscape(f"hash source must not be a symlink: {path}")
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    size = 0
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
    finally:
        os.close(fd)
    return {"size": size, "md5": md5.hexdigest(), "sha256": sha256.hexdigest()}
