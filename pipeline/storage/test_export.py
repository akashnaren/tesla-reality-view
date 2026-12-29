"""Export marks a synthetic final render ready for Drive. Temp dirs only."""

import tempfile
import unittest
from pathlib import Path

from pipeline.storage.export import ExportError, export_final
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import load_manifest
from pipeline.storage.workspace import prepare_run

GB = 1024 ** 3


def ok_usage():
    return {
        "total": 200 * GB,
        "used": 50 * GB,
        "free": 150 * GB,
        "used_pct": 25.0,
        "free_gb": 150.0,
    }


class ExportFinal(unittest.TestCase):
    def setUp(self):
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
        self.final = Path(self.tmp.name) / "final.mp4"
        self.final.write_bytes(b"final-render-bytes")

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_marks_ready_and_hashes_the_copy(self):
        record = export_final(self.run, self.final)
        self.assertTrue(record["ready_for_drive"])
        dest = self.run / "export" / "final.mp4"
        self.assertTrue(dest.is_file())
        self.assertEqual(dest.read_bytes(), b"final-render-bytes")
        hashes = file_hashes(dest)
        self.assertEqual(record["md5"], hashes["md5"])
        self.assertEqual(record["size"], hashes["size"])
        manifest = load_manifest(self.run)
        self.assertEqual(manifest["status"], "ready_for_drive")
        self.assertTrue(self.final.is_file())
        self.assertTrue(self.clip.is_file())

    def test_source_clip_cannot_be_exported(self):
        with self.assertRaises(ExportError):
            export_final(self.run, self.clip)
        self.assertTrue(self.clip.is_file())

    def test_empty_final_is_refused(self):
        empty = Path(self.tmp.name) / "empty.mp4"
        empty.write_bytes(b"")
        with self.assertRaises(ExportError):
            export_final(self.run, empty)

    def test_protected_path_is_refused(self):
        from unittest import mock

        with mock.patch("pipeline.storage.export.is_protected", return_value=True):
            with self.assertRaises(ExportError):
                export_final(self.run, self.final)
        self.assertTrue(self.final.is_file())


if __name__ == "__main__":
    unittest.main()
