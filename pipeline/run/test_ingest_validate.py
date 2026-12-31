"""Ingest validation on a begin() generation layout. Temp dirs only."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
if str(RUN) not in sys.path:
    sys.path.insert(0, str(RUN))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from transactions import begin, initialize, promote

from pipeline.common.cams import CAMS


def _drive():
    import drive

    return drive


def _jpeg(path, size=(32, 24)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (40, 40, 40)).save(path, format="JPEG", quality=90)


class IngestValidate(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        self.run.mkdir()
        self.fingerprint = self.run / "0123456789abcdef"
        initialize(self.fingerprint)
        inventory = begin(self.fingerprint, "inventory", [])
        payload = dict(
            clips=["clip"],
            windows=[[0.0, 1.0]],
            counts={cam: 2 for cam in CAMS},
            window=[0.0, 1.0],
        )
        (inventory / "inventory.json").write_text(json.dumps(payload))
        (inventory / "data").mkdir()
        promote(self.fingerprint, inventory)
        self.ingest = begin(self.fingerprint, "ingest", ["data"])
        self.assertTrue((self.ingest / "inventory.json").is_symlink())
        data = self.ingest / "data" / "drive"
        data.mkdir(parents=True)
        t = np.array([0.0, 0.5])
        np.savez(
            data / "timeline.npz",
            t=t,
            speed=np.array([1.0, 1.0]),
            x=np.array([0.0, 0.5]),
            y=np.array([0.0, 0.0]),
            yaw=np.array([0.0, 0.0]),
        )
        (data / "meta.json").write_text(
            json.dumps(dict(cams=list(CAMS), sizes={cam: [32, 24] for cam in CAMS}))
        )
        for cam in CAMS:
            rows = [dict(n=n, t=float(stamp)) for n, stamp in enumerate(t)]
            (data / "cams").mkdir(exist_ok=True)
            (data / "cams" / f"{cam}.json").write_text(json.dumps(rows))
            for n in (0, 1):
                _jpeg(data / "frames" / cam / f"{n:06d}.jpg")

    def tearDown(self):
        self.tmp.cleanup()

    def test_begin_inventory_link_validates(self):
        drive = _drive()
        drive.validate(self.ingest, "ingest")
        drive.validate(self.ingest, "inventory")

    def test_outside_inventory_symlink_is_refused(self):
        outside = Path(self.tmp.name) / "outside-inventory.json"
        outside.write_text((self.ingest / "inventory.json").read_text())
        link = self.ingest / "inventory.json"
        link.unlink()
        link.symlink_to(outside)
        with self.assertRaises(ValueError) as caught:
            _drive().validate(self.ingest, "ingest")
        self.assertIn("refusing to read a symlink", str(caught.exception))
        self.assertTrue(outside.is_file())

    def test_inventory_symlink_to_other_name_is_refused(self):
        other = self.ingest / "notes.json"
        other.write_text((self.ingest / "inventory.json").read_text())
        link = self.ingest / "inventory.json"
        link.unlink()
        link.symlink_to(other)
        with self.assertRaises(ValueError) as caught:
            _drive().read(link)
        self.assertIn("refusing to read a symlink", str(caught.exception))

    def test_nested_inventory_symlink_is_refused(self):
        nested = self.ingest / "work" / "inventory.json"
        nested.parent.mkdir()
        nested.symlink_to(self.ingest / "inventory.json")
        with self.assertRaises(ValueError) as caught:
            _drive().read(nested)
        self.assertIn("refusing to read a symlink", str(caught.exception))

    def test_meta_symlink_is_refused(self):
        meta = self.ingest / "data" / "drive" / "meta.json"
        real = self.ingest / "data" / "drive" / "meta-real.json"
        real.write_text(meta.read_text())
        meta.unlink()
        meta.symlink_to(real)
        with self.assertRaises(ValueError) as caught:
            _drive().validate(self.ingest, "ingest")
        self.assertIn("refusing to read a symlink", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
