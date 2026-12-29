"""Unit checks for the Mac mini render-target gate. No footage."""

import unittest
from unittest import mock

from pipeline.common import render_target


class RenderTarget(unittest.TestCase):
    def test_config_names_the_mac_mini(self):
        cfg = render_target.load_config()
        self.assertEqual(cfg["default_target"], "mac-mini")
        self.assertEqual(cfg["only_render_target"], "mac-mini")
        self.assertEqual(cfg["require_platform"], "darwin")
        self.assertIn("arm64", cfg["require_machine"])
        self.assertEqual(cfg["source_clips"], "never deleted")
        self.assertEqual(
            cfg["work_root"],
            "~/Library/Caches/tesla-reality-view/runs/<run_id>/",
        )
        self.assertIn("deletes nothing", cfg["disposal"])
        self.assertIn("cache work root", cfg["work_root_status"])

    def test_apple_silicon_mac_is_allowed(self):
        self.assertTrue(
            render_target.host_is_render_target(system="Darwin", machine="arm64")
        )

    def test_linux_is_refused_without_override(self):
        with self.assertRaises(SystemExit) as raised:
            render_target.require_render_host(
                system="Linux", machine="x86_64", env={}
            )
        self.assertIn("Render on your Mac", str(raised.exception))

    def test_override_is_accepted_for_tests(self):
        render_target.require_render_host(
            cli_override=True, system="Linux", machine="x86_64", env={}
        )
        render_target.require_render_host(
            system="Linux",
            machine="x86_64",
            env={"RS_ALLOW_NON_MAC_RENDER": "1"},
        )

    def test_intel_mac_is_refused(self):
        self.assertFalse(
            render_target.host_is_render_target(system="Darwin", machine="x86_64")
        )


if __name__ == "__main__":
    unittest.main()
