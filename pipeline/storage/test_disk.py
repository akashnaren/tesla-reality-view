"""Disk-pressure thresholds from the storage spec. Injected usage only."""

import os
import tempfile
import unittest
from pathlib import Path

from pipeline.storage.config import load_config
from pipeline.storage.disk import DiskPressureStop, check_disk_pressure, estimate_working_space

GB = 1024 ** 3


def usage(used_pct, free_gb, total_gb=200):
    total = int(total_gb * GB)
    free = int(free_gb * GB)
    used = int(total * used_pct / 100)
    return {
        "total": total,
        "used": used,
        "free": free,
        "used_pct": used_pct,
        "free_gb": free_gb,
    }


class DiskPressure(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.cfg = load_config()

    def tearDown(self):
        self.tmp.cleanup()

    def test_config_defaults_match_spec(self):
        self.assertEqual(self.cfg["disk_warn_used_pct"], 80)
        self.assertEqual(self.cfg["disk_warn_free_gb"], 40)
        self.assertEqual(self.cfg["disk_stop_used_pct"], 85)
        self.assertEqual(self.cfg["disk_stop_free_gb"], 20)
        self.assertEqual(self.cfg["disk_stop_working_space_fraction"], 0.5)
        self.assertIsNone(self.cfg["model_weight_size_cap_bytes"])
        self.assertEqual(self.cfg["ttl_model_weights_days"], 30)

    def test_ok_when_plenty_of_space(self):
        report = check_disk_pressure(
            self.path, config=self.cfg, usage=usage(50, 80), estimated_working_space=1
        )
        self.assertEqual(report["level"], "ok")

    def test_warn_at_80_percent(self):
        report = check_disk_pressure(
            self.path, config=self.cfg, usage=usage(80, 50), estimated_working_space=1
        )
        self.assertEqual(report["level"], "warn")

    def test_warn_under_40gb_free(self):
        report = check_disk_pressure(
            self.path, config=self.cfg, usage=usage(50, 39), estimated_working_space=1
        )
        self.assertEqual(report["level"], "warn")

    def test_stop_at_85_percent(self):
        with self.assertRaises(DiskPressureStop):
            check_disk_pressure(
                self.path, config=self.cfg, usage=usage(85, 50), estimated_working_space=1
            )

    def test_stop_under_20gb_free(self):
        with self.assertRaises(DiskPressureStop):
            check_disk_pressure(
                self.path, config=self.cfg, usage=usage(40, 19), estimated_working_space=1
            )

    def test_stop_when_estimate_exceeds_half_free(self):
        with self.assertRaises(DiskPressureStop):
            check_disk_pressure(
                self.path,
                config=self.cfg,
                usage=usage(40, 40),
                estimated_working_space=21 * GB,
            )

    def test_estimate_uses_source_multiplier(self):
        footage = self.path / "clips"
        footage.mkdir()
        (footage / "front.mp4").write_bytes(b"x" * 100)
        self.assertEqual(
            estimate_working_space(footage, config=self.cfg),
            100 * self.cfg["working_space_source_multiplier"],
        )


if __name__ == "__main__":
    unittest.main()
