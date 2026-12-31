"""Unstubbed ingest re-extraction on a begin() layout. Synthetic clips only.

This test lives on the frame-cleanup branch because re-extraction is not
present earlier in the stack.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import av

REPO = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
if str(RUN) not in sys.path:
    sys.path.insert(0, str(RUN))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from transactions import begin, initialize, promote

from pipeline.common.cams import CAMS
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


def _varint(value):
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _sei_prefix(seq):
    body = bytearray()
    body += _varint((3 << 3) | 0) + _varint(seq)
    body += _varint((4 << 3) | 5) + struct.pack("<f", 5.0)
    body += _varint((11 << 3) | 1) + struct.pack("<d", 37.0)
    body += _varint((12 << 3) | 1) + struct.pack("<d", -122.0)
    body += _varint((13 << 3) | 5) + struct.pack("<f", 90.0)
    nal = bytes([0x06, 0x00, 0x00, 0x42, 0x69]) + bytes(body) + b"\x80"
    return struct.pack(">I", len(nal)) + nal


def _make_clip(path):
    plain = path.with_suffix(".plain.mp4")
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=32x24:r=10",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-g",
            "4",
            str(plain),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    source = av.open(str(plain))
    stream = source.streams.video[0]
    dest = av.open(str(path), "w")
    out_stream = dest.add_stream_from_template(stream)
    seq = 100
    for packet in source.demux(stream):
        if not packet.size:
            continue
        rewritten = av.Packet(_sei_prefix(seq) + bytes(packet))
        seq += 1
        rewritten.pts = packet.pts
        rewritten.dts = packet.dts
        rewritten.stream = out_stream
        dest.mux(rewritten)
    dest.close()
    source.close()
    plain.unlink()


def _drive():
    import drive

    return drive


class IngestReextract(unittest.TestCase):
    def setUp(self):
        os.environ["RS_STORAGE_TEST"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.footage = Path(self.tmp.name) / "clips"
        self.footage.mkdir()
        paths = {}
        for cam in CAMS:
            clip = self.footage / f"clip-{cam}.mp4"
            _make_clip(clip)
            paths[cam] = str(clip)
        self.run = prepare_run(
            "demo",
            footage=self.footage,
            root=self.root,
            usage=ok_usage(),
            estimated_working_space=1,
        )["path"]
        fingerprint = self.run / "0123456789abcdef"
        initialize(fingerprint)
        inventory = begin(fingerprint, "inventory", [])
        payload = dict(
            clips=[
                dict(
                    name="clip",
                    paths=paths,
                    starts={cam: 0 for cam in CAMS},
                    seq=[100, 103],
                )
            ],
            seq0=100,
            fps=10.0,
            counts={cam: 4 for cam in CAMS},
            windows=[[0.0, 0.3]],
            window=[0.0, 0.3],
        )
        (inventory / "inventory.json").write_text(json.dumps(payload))
        (inventory / "data").mkdir()
        promote(fingerprint, inventory)
        self.ingest = begin(fingerprint, "ingest", ["data"])
        self.assertTrue((self.ingest / "inventory.json").is_symlink())
        cwd = Path.cwd()
        os.chdir(self.ingest)
        try:
            from raw import ingest

            ingest()
        finally:
            os.chdir(cwd)

    def tearDown(self):
        self.tmp.cleanup()

    def test_validate_reextracts_removed_frames_with_real_decoder(self):
        drive = _drive()
        drive.validate(self.ingest, "ingest")
        frames = sorted((self.ingest / "data" / "drive" / "frames").rglob("*.jpg"))
        before = {path.name + path.parent.name: path.read_bytes() for path in frames}
        self.assertEqual(len(before), 16)
        for path in frames:
            path.unlink()
        drive.validate(self.ingest, "ingest")
        restored = sorted((self.ingest / "data" / "drive" / "frames").rglob("*.jpg"))
        after = {path.name + path.parent.name: path.read_bytes() for path in restored}
        self.assertEqual(after, before)
        self.assertTrue((self.ingest / "inventory.json").is_symlink())
        for cam in CAMS:
            self.assertTrue((self.footage / f"clip-{cam}.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
