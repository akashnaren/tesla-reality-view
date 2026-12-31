"""Cleanup holds runner.lock for the whole apply. Temp dirs only."""

import fcntl
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))
from transactions import lock

from pipeline.storage.cleanup import cleanup
from pipeline.storage.drive_proof import verify_drive_proof
from pipeline.storage.export import export_final
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import record_written, refresh_manifest
from pipeline.storage.workspace import mark_encoded, prepare_run

GB = 1024 ** 3
FOLDER = "1BSIyv2Bo5FGz_hoFWsT9-UBQt_Vvqypg"


def ok_usage():
    return {
        "total": 200 * GB,
        "used": 50 * GB,
        "free": 150 * GB,
        "used_pct": 25.0,
        "free_gb": 150.0,
    }


class CleanupLock(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.footage = Path(self.tmp.name) / "clips"
        self.footage.mkdir()
        self.clip = self.footage / "front.mp4"
        self.clip.write_bytes(b"source-clip")
        self.run = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )["path"]
        self.frame = self.run / "frames" / "0001.png"
        self.frame.parent.mkdir()
        self.frame.write_bytes(b"frame")
        record_written(self.frame)

    def tearDown(self):
        self.tmp.cleanup()

    def _prove(self):
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)

        def fetcher(file_id):
            return {
                "id": "drive-file-1",
                "size": hashes["size"],
                "md5Checksum": hashes["md5"],
            }

        verify_drive_proof(
            self.run,
            {
                "id": "drive-file-1",
                "parents": [FOLDER],
                "trashed": False,
                "size": str(hashes["size"]),
                "md5Checksum": hashes["md5"],
            },
            fetcher=fetcher,
        )
        return fetcher

    def test_apply_holds_runner_lock_during_delete(self):
        mark_encoded(self.run)
        fetcher = self._prove()
        refresh_manifest(self.run)
        seen = []
        real_unlink = os.unlink

        def watching(path, *args, **kwargs):
            fd = os.open(str(self.run / "runner.lock"), os.O_RDWR)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    seen.append("held")
                else:
                    seen.append("free")
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
            return real_unlink(path, *args, **kwargs)

        with mock.patch("os.unlink", watching):
            cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        self.assertIn("held", seen)
        self.assertNotIn("free", seen)
        self.assertFalse(self.frame.exists())
        self.assertTrue(self.clip.is_file())

    def test_lock_release_mid_pass_stops_further_deletes(self):
        second = self.run / "frames" / "0002.png"
        second.write_bytes(b"frame-two")
        record_written(second)
        mark_encoded(self.run)
        fetcher = self._prove()
        refresh_manifest(self.run)
        real_unlink = os.unlink
        released = []

        def release_after_first(path, *args, **kwargs):
            result = real_unlink(path, *args, **kwargs)
            if not released:
                released.append(path)
                lock_path = str(self.run / "runner.lock")
                for fd_name in os.listdir("/proc/self/fd"):
                    try:
                        target = os.readlink(f"/proc/self/fd/{fd_name}")
                    except OSError:
                        continue
                    if target == lock_path:
                        fcntl.flock(int(fd_name), fcntl.LOCK_UN)
            return result

        with mock.patch("os.unlink", release_after_first):
            cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
        self.assertEqual(len(released), 1)
        remaining = [path for path in (self.frame, second) if path.exists()]
        self.assertEqual(len(remaining), 1)
        self.assertTrue(self.clip.is_file())

    def test_runner_lock_still_blocks_apply(self):
        mark_encoded(self.run)
        fetcher = self._prove()
        refresh_manifest(self.run)
        with lock(self.run / "runner.lock", False, {"pid": os.getpid()}, drive="demo"):
            cleanup(runs_root=self.root, apply=True, fetcher=fetcher)
            self.assertEqual(self.frame.read_bytes(), b"frame")


if __name__ == "__main__":
    unittest.main()
