"""Drive proof uses fake metadata. Never talks to Google Drive."""

import os
import tempfile
import unittest
from pathlib import Path

from pipeline.storage.config import load_config
from pipeline.storage.drive_proof import (
    DriveProofError,
    prove_run,
    reverify_stored_proof,
    verify_drive_proof,
)
from pipeline.storage.export import export_final
from pipeline.storage.hashes import file_hashes
from pipeline.storage.manifest import load_manifest, save_manifest
from pipeline.storage.workspace import prepare_run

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


class DriveProof(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.footage = Path(self.tmp.name) / "clips"
        self.footage.mkdir()
        (self.footage / "front.mp4").write_bytes(b"source-clip")
        self.run = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )["path"]
        final = Path(self.tmp.name) / "final.mp4"
        final.write_bytes(b"final-render-bytes")
        export_final(self.run, final)
        self.local = self.run / "export" / "final.mp4"
        self.hashes = file_hashes(self.local)
        self.cfg = load_config()

    def tearDown(self):
        self.tmp.cleanup()

    def meta(self, **overrides):
        data = {
            "id": "drive-file-1",
            "parents": [FOLDER],
            "trashed": False,
            "size": str(self.hashes["size"]),
            "md5Checksum": self.hashes["md5"],
            "webViewLink": "https://drive.google.com/file/d/drive-file-1/view",
        }
        data.update(overrides)
        return data

    def test_passing_proof_appends_manifest_and_keeps_local_file(self):
        record = verify_drive_proof(self.run, self.meta(), config=self.cfg)
        self.assertEqual(record["drive_file_id"], "drive-file-1")
        self.assertEqual(record["md5"], self.hashes["md5"])
        self.assertEqual(record["run_id"], "demo")
        manifest = load_manifest(self.run)
        self.assertEqual(len(manifest["drive_proofs"]), 1)
        self.assertEqual(manifest["drive_proofs"][0]["filename"], "final.mp4")
        self.assertTrue(self.local.is_file())
        self.assertEqual(manifest["status"], "drive_unverified")
        self.assertFalse(record["verified"])

    def test_wrong_parent_aborts(self):
        with self.assertRaises(DriveProofError):
            verify_drive_proof(self.run, self.meta(parents=["other-folder"]))
        self.assertTrue(self.local.is_file())
        self.assertIsNone(load_manifest(self.run).get("drive_proof"))

    def test_trashed_aborts(self):
        with self.assertRaises(DriveProofError):
            verify_drive_proof(self.run, self.meta(trashed=True))
        self.assertTrue(self.local.is_file())

    def test_size_mismatch_aborts(self):
        with self.assertRaises(DriveProofError):
            verify_drive_proof(self.run, self.meta(size="1"))
        self.assertTrue(self.local.is_file())

    def test_zero_size_aborts(self):
        with self.assertRaises(DriveProofError):
            verify_drive_proof(self.run, self.meta(size="0"))

    def test_checksum_mismatch_aborts(self):
        with self.assertRaises(DriveProofError):
            verify_drive_proof(self.run, self.meta(md5Checksum="0" * 32))
        self.assertTrue(self.local.is_file())

    def test_sha256_accepted_when_md5_absent(self):
        metadata = self.meta()
        del metadata["md5Checksum"]
        metadata["sha256Checksum"] = self.hashes["sha256"]
        record = verify_drive_proof(self.run, metadata, config=self.cfg)
        self.assertEqual(record["size"], self.hashes["size"])

    def test_missing_checksum_aborts(self):
        metadata = self.meta()
        del metadata["md5Checksum"]
        with self.assertRaises(DriveProofError):
            verify_drive_proof(self.run, metadata)

    def test_h3_missing_trashed_aborts(self):
        metadata = self.meta()
        del metadata["trashed"]
        with self.assertRaises(DriveProofError):
            verify_drive_proof(self.run, metadata)
        self.assertTrue(self.local.is_file())
        self.assertIsNone(load_manifest(self.run).get("drive_proof"))

    def test_h4_reverify_rejects_tampered_local_file(self):
        verify_drive_proof(self.run, self.meta(), config=self.cfg)
        self.local.write_bytes(b"TAMPERED-AFTER-PROOF")
        with self.assertRaises(DriveProofError):
            reverify_stored_proof(self.run, config=self.cfg)
        self.assertTrue(self.local.is_file())

    def test_h4_forged_proof_flag_without_metadata_fails_reverify(self):
        manifest = load_manifest(self.run)
        manifest["drive_proof"] = {"forged": True}
        manifest["status"] = "drive_verified"
        save_manifest(self.run, manifest)
        with self.assertRaises(DriveProofError):
            reverify_stored_proof(self.run, config=self.cfg)
        self.assertTrue(self.local.is_file())

    def test_h5_prove_run_rejects_dotdot(self):
        with self.assertRaises(ValueError):
            prove_run("../demo", self.meta(), root=self.root)
        self.assertTrue(self.local.is_file())

    def test_metadata_only_proof_is_unverified(self):
        record = verify_drive_proof(self.run, self.meta(), config=self.cfg)
        self.assertFalse(record["verified"])
        self.assertEqual(record["verification"], "unverified")
        checked = reverify_stored_proof(self.run, config=self.cfg)
        self.assertFalse(checked["verified"])

    def test_live_fetch_marks_proof_verified(self):
        def fetcher(file_id):
            self.assertEqual(file_id, "drive-file-1")
            return {
                "id": "drive-file-1",
                "size": self.hashes["size"],
                "md5Checksum": self.hashes["md5"],
            }

        record = verify_drive_proof(
            self.run, self.meta(), config=self.cfg, fetcher=fetcher
        )
        self.assertTrue(record["verified"])
        checked = reverify_stored_proof(self.run, config=self.cfg, fetcher=fetcher)
        self.assertTrue(checked["verified"])


if __name__ == "__main__":
    unittest.main()
