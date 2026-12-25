# Tesla Reality View

4-camera 3D Gaussian Splatting from Tesla Dashcam footage, running on Apple Silicon.

This repository is a patched copy of [R44VC0RP/dashsplat](https://github.com/R44VC0RP/dashsplat) by Ryan Vogel, based on commit `56c652f`. Upstream dashsplat rebuilds an orbitable 3D scene from a six-camera HW4 Tesla Model 3 drive. This fork adapts that pipeline to **four** `1280×960` cameras (front, back, left repeater, right repeater; no B-pillar cameras) and runs it end to end on an Apple Silicon Mac with PyTorch MPS and `metalsplat`.

The ego car in the viewer is a pre-Juniper 2021–2023 Tesla Model Y in Pearl White, night-lit, with four wheel pivots.

## Millbrae night drive

Full Geometry reconstruction of a 60-second night drive at the 101 S Millbrae offramp, finished in **2 h 15 m**:

- 85 tiles
- 3.06 million static splats
- 52 tracked movers

The four-camera self-calibration landed at **0.76–1.01 px RMS**. The viewer uses a dark night sky and a HUD clock that starts at 9:51 PM.

![Chase view at 5 seconds, HUD clock 9:51 PM](docs/media/modely-real-t5.0.png)

*Rendered chase view at 5 s of the Millbrae reconstruction.*

![Chase view at 15 seconds](docs/media/modely-real-t15.0.png)

*Rendered chase view at 15 s.*

![Close crop of the Model Y ego car](docs/media/modely-real-t5-crop.png)

*Close crop of the Pearl White pre-Juniper Model Y.*

**Demo video (60 s):** [docs/media/millbrae-full-60s-modely.mp4](docs/media/millbrae-full-60s-modely.mp4)

These files are rendered reconstructions. Raw dashcam clips, model weights, and GPS-bearing SEI or scene dumps are not included.

## What changed for four cameras

The upstream pipeline assumed six cameras and the two B-pillar lenses. The patches:

- Add `pipeline/common/cams.py`, which selects the four-camera HW3 Model Y set by default (`front`, `back`, `left_repeater`, `right_repeater`). Set `RS_CAMS=6` to restore the six-camera HW4 set.
- Generalize hardcoded camera counts in ingest, calibration, poses, road, depth, photo, ground atlas, live map, stitch, and the runner so those stages follow the active camera list.
- Add time-shifted front-to-repeater calibration pairs, because the four-camera rig has no pillar cameras to link the front camera to the repeaters.
- Add `pipeline/calib/build_prior_rig.py`, a Model Y HW3 prior rig used only as a fallback if a night bundle adjustment has too few cross-lens matches.
- Load `viewer/public/models/modely2023.glb` as the ego car, and keep the upstream Model 3 for clean traffic vehicles.
- Detect a night sky panorama and switch the sky dome, horizon, and car lighting to night.
- Set the HUD clock to 9:51 PM on 7 September 2026 and change the Memory legend from six cameras to four.
- Import `NC` in `pipeline/photo/live_v2.py`, which the four-camera edit used without importing.

The original upstream README is kept as [README-upstream.md](README-upstream.md).

## Setup and run

Apple Silicon Mac:

- Xcode command-line tools
- Homebrew `ceres-solver`, `cmake`, `ffmpeg`, and `uv`
- Bun
- Python 3.12 virtualenv with PyTorch on MPS, `numpy<2`, OpenCV, SciPy, Pillow, and the other stage dependencies listed in the upstream stage READMEs

```sh
cd viewer && bun install && bun run build && cd ..
mkdir -p scene
bun deploy/serve.ts viewer/dist scene 8090 127.0.0.1
```

Put four-camera clips (front, back, left repeater, right repeater), `1280×960`, with Tesla SEI telemetry, in a folder. Install a calibrated rig at `calib/rig.json` plus `calib/masks/`. This repository does not ship footage or a rig. Calibration can be solved from the footage; `pipeline/calib/build_prior_rig.py` is the fallback prior.

From the repository root, with the four-camera set as the default:

```sh
.venv/bin/python pipeline/run/drive.py run /path/to/clips --name my-drive
.venv/bin/python pipeline/run/drive.py run /path/to/clips --name my-drive --quality full
.venv/bin/python pipeline/run/drive.py status --name my-drive
```

Open `http://127.0.0.1:8090/?scene=my-drive`.

Model weights are downloaded at run time and are not in this repository. Several of those models are non-commercial. See [THIRD_PARTY.md](THIRD_PARTY.md).

An NVIDIA Linux path from upstream is described in [README-upstream.md](README-upstream.md) and [pipeline/cuda](pipeline/cuda/README.md). The Millbrae result above was produced on Apple Silicon.

## Licence and attribution

- **Code:** Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Upstream:** [R44VC0RP/dashsplat](https://github.com/R44VC0RP/dashsplat) by Ryan Vogel, commit `56c652f`. Copyright 2026 Ryan Vogel. The upstream author's images, videos, and documents remain CC BY 4.0, as stated in NOTICE.
- **Ego car model:** `viewer/public/models/modely2023.glb` is **"2021 Tesla Model Y"** by [tonielpro520](https://sketchfab.com/tonielpro520), [Sketchfab](https://sketchfab.com/3d-models/2021-tesla-model-y-59e2ead369984b1a85c800ff6cf6789d), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), sourced via [Franky-01/ModelYMate](https://github.com/Franky-01/ModelYMate). Modified for this project: prepared as the ego car with four wheel pivots, then meshopt-compressed. The Model Y design and Tesla names belong to Tesla, Inc.
- **Traffic car model:** `viewer/public/models/model3.glb` is **"2024 Tesla Model 3"** by RBLXSupercars, CC BY 4.0, from upstream dashsplat.
- Street names in `viewer/public/streets.json` are © OpenStreetMap contributors, ODbL.

This is an independent project. It is not affiliated with, endorsed by, or sponsored by Tesla, Inc.
