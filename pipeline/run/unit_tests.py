"""Run the synthetic unit suite. No real footage, no full render.

    python -m pipeline.run.unit_tests
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
os.environ["RS_STORAGE_TEST"] = "1"

COMMANDS = [
    [PY, "-m", "pipeline.common.test_render_target"],
    [PY, "-m", "pipeline.storage.test_paths"],
    [PY, "-m", "pipeline.storage.test_disk"],
    [PY, "-m", "pipeline.storage.test_workspace"],
    [PY, "-m", "pipeline.storage.test_export"],
    [PY, "-m", "pipeline.storage.test_drive_proof"],
    [PY, "-m", "pipeline.storage.test_cleanup"],
    [PY, "-m", "pipeline.storage.test_frame_cleanup"],
    [PY, "-m", "pipeline.storage.test_failed_cleanup"],
    [PY, "-m", "pipeline.storage.test_cleanup_lock"],
    [PY, "-m", "pipeline.groundtex.test_atlas_pr8"],
    [PY, "-m", "pipeline.groundtex.test_atlas_pr9"],
    [PY, "-m", "pipeline.common.epipolar_selftest"],
    [PY, "-m", "pipeline.run.raw_selftest"],
    [PY, "-m", "pipeline.heldout.selftest"],
    [PY, "-m", "pipeline.poses.test_determinism"],
    [PY, "-m", "pipeline.run.test_stage_cache"],
    [PY, "-m", "pipeline.run.test_ingest_validate"],
    [PY, "-m", "pipeline.run.test_ingest_reextract"],
]


def main():
    failed = []
    for cmd in COMMANDS:
        print("$", " ".join(cmd), flush=True)
        result = subprocess.run(cmd, cwd=REPO, env=os.environ.copy())
        if result.returncode != 0:
            failed.append((cmd, result.returncode))
    if failed:
        for cmd, code in failed:
            print("FAILED", code, " ".join(cmd), file=sys.stderr)
        raise SystemExit(1)
    print("unit suite passed", flush=True)


if __name__ == "__main__":
    main()
