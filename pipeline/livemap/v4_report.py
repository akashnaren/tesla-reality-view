"""Write the reproducible slice handoff from verified PLYs and rendered evidence."""

from .v4_verify import *


def report():
    root = RS / "pipeline/livemap"
    s, v, p, m = [
        json.loads((V4 / ("slice-" + f + ".json")).read_text())
        for f in ["summary", "verified", "proof", "traffic"]
    ]
    out = dict(build=s, scene=v, photographs_and_video=p, traffic=m)
    (root / "measurements-v4.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    report()
