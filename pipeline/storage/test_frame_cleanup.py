"""Extracted generation JPEGs: delete only recorded files after a verified export."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))

from pipeline.storage.cleanup import cleanup
from pipeline.storage.drive_proof import verify_drive_proof
from pipeline.storage.export import export_final
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import record_written, refresh_manifest
from pipeline.storage.workspace import mark_encoded, mark_failed, prepare_run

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


class FrameCleanup(unittest.TestCase):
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

    def tearDown(self):
        self.tmp.cleanup()

    def _jpeg(self, generation, name="000001.jpg", payload=b"frame-jpeg"):
        path = (
            self.run
            / ".generations"
            / generation
            / "data"
            / "drive"
            / "frames"
            / "front"
            / name
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def _prove(self):
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        local = self.run / "export" / "final.mp4"
        hashes = file_hashes(local)
        metadata = {
            "id": "drive-file-1",
            "parents": [FOLDER],
            "trashed": False,
            "size": str(hashes["size"]),
            "md5Checksum": hashes["md5"],
        }

        def fetcher(file_id):
            self.assertEqual(file_id, "drive-file-1")
            return {
                "id": "drive-file-1",
                "size": hashes["size"],
                "md5Checksum": hashes["md5"],
            }

        self.fetcher = fetcher
        verify_drive_proof(self.run, metadata, fetcher=fetcher)
        return local

    def _survive(self, path, payload):
        for _ in range(2):
            cleanup(runs_root=self.root, apply=True, fetcher=getattr(self, "fetcher", None))
            self.assertEqual(path.read_bytes(), payload)

    def test_recorded_generation_jpeg_deleted_after_verified_export(self):
        stale = self._jpeg("old")
        record_written(stale)
        live = self._jpeg("live", payload=b"live-jpeg")
        record_written(live)
        (self.run / "current").symlink_to(self.run / ".generations" / "live")
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        self.assertFalse(stale.exists())
        self.assertEqual(live.read_bytes(), b"live-jpeg")
        self.assertTrue(self.clip.is_file())

    def test_unverified_export_keeps_recorded_generation_jpeg(self):
        stale = self._jpeg("old")
        record_written(stale)
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")

    def test_unrecorded_secret_and_replaced_frames_survive(self):
        notes = self._jpeg("old", name="notes.txt", payload=b"late notes")
        secret = self._jpeg("old", name="id_rsa", payload=b"synthetic-key")
        replaced = self._jpeg("old", payload=b"pipeline-jpeg")
        record_written(replaced)
        replaced.write_bytes(b"user replacement")
        unrecorded = self._jpeg("old", name="000002.jpg", payload=b"user-jpeg")
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        self._survive(notes, b"late notes")
        self._survive(secret, b"synthetic-key")
        self._survive(replaced, b"user replacement")
        self._survive(unrecorded, b"user-jpeg")
        self.assertTrue(self.clip.is_file())

    def test_files_added_during_run_survive_repeated_cleanup(self):
        notes = self.run / "frames" / "notes.txt"
        secret = self.run / "frames" / "id_rsa"
        notes.parent.mkdir()
        notes.write_bytes(b"late notes")
        secret.write_bytes(b"synthetic-key")
        refresh_manifest(self.run)
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        self._survive(notes, b"late notes")
        self._survive(secret, b"synthetic-key")

    def test_files_added_after_encode_survive_repeated_cleanup(self):
        mark_encoded(self.run)
        refresh_manifest(self.run)
        notes = self._jpeg("old", name="notes.txt", payload=b"after encode")
        secret = self._jpeg("old", name="id_rsa", payload=b"synthetic-key")
        self._prove()
        refresh_manifest(self.run)
        self._survive(notes, b"after encode")
        self._survive(secret, b"synthetic-key")

    def test_files_added_later_survive_repeated_cleanup(self):
        self._prove()
        mark_encoded(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, fetcher=self.fetcher)
        notes = self._jpeg("old", name="notes.txt", payload=b"later notes")
        secret = self._jpeg("old", name="id_rsa", payload=b"synthetic-key")
        refresh_manifest(self.run)
        self._survive(notes, b"later notes")
        self._survive(secret, b"synthetic-key")

    def test_failed_generation_jpeg_waits_24h(self):
        stale = self._jpeg("old")
        record_written(stale)
        mark_failed(self.run)
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True)
        self.assertEqual(stale.read_bytes(), b"frame-jpeg")
        old = time.time() - 25 * 3600
        os.utime(stale, (old, old))
        refresh_manifest(self.run)
        cleanup(runs_root=self.root, apply=True, now=time.time())
        self.assertFalse(stale.exists())
        self.assertTrue(self.clip.is_file())


if __name__ == "__main__":
    unittest.main()
