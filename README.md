# Tesla Reality View

**Render on your Mac.** The Mac mini is the default and only render target. `pipeline/run/drive.py` refuses to run off macOS and Apple Silicon unless `--allow-non-mac-render` is passed for unit tests on synthetic fixtures. Cloud machines and CI build and unit-test; they do not render real footage.

The finished render is uploaded to Google Drive. Render working files live under `~/Library/Caches/tesla-reality-view/runs/<run_id>/`. Each run writes `run-manifest.json` listing every temp file created there. Disk pressure is checked before a run: 80% used or under 40 GB free warns; 85% used, under 20 GB free, or estimated working space over half of free space refuses the render. Run ids and paths fail closed: `..` and symlink run directories are refused, and a non-default `RS_WORK_ROOT` is allowed only with `RS_STORAGE_TEST=1`. `python -m pipeline.storage export` copies the final render into the run's `export/` directory and marks it ready for Drive. `python -m pipeline.storage prove` checks Drive metadata (parent folder, `trashed == false` present, size, checksum) and appends the proof to the manifest. Metadata checks cannot prove Drive still holds the file without a live Drive fetch. `python -m pipeline.storage cleanup` is dry-run by default; `--apply` deletes eligible scratch and intermediates inside the work root. Published scenes and live symlink targets are never deleted. Final-video deletion stays report-only for the first two checksum-gate renders. Source TeslaCam clips are never deleted. Do not commit render artifacts.

4-camera 3D Gaussian Splatting from Tesla Dashcam footage, running end to end on Apple Silicon.

This repository rebuilds an orbitable 3D scene from a six-camera HW4 Tesla Model Y drive. This fork adapts that pipeline to **four** `1280×960` cameras (front, back, left repeater, right repeater; no B-pillar cameras) and runs it on an Apple Silicon Mac with PyTorch MPS and `metalsplat`. It is an ongoing project: the Millbrae night drive below is the first full reconstruction, and later iterations are listed under [Roadmap](#roadmap).

The car in the viewer is a pre-Juniper 2021–2023 Tesla Model Y in Pearl White, night-lit, with four wheel pivots.

## How it works

One command, `pipeline/run/drive.py`, takes the raw clips to a published scene. The preview tier builds the trajectory, the calibrated rig, the road, and the vehicle tracks. The Full Geometry tier (`--quality full`) adds production depth and masks, vehicle removal, teacher views, and the splat fit.

| Stage | What it does |
| --- | --- |
| SEI decode ([`pipeline/ingest`](pipeline/ingest/ingest.py)) | Decodes the four camera streams and reads the telemetry Tesla embeds in each frame's SEI metadata (speed, heading, GPS, steering), then dead-reckons a trajectory |
| 4-camera self-calibration ([`pipeline/calib`](pipeline/calib/README.md)) | Solves each lens and its pose on the car from the footage itself. With no B-pillar cameras, time-shifted front-to-repeater pairs link the front camera to the repeaters. On the Millbrae drive the fit landed at **0.76–1.01 px RMS** |
| Poses and road ([`pipeline/poses`](pipeline/poses/README.md), [`pipeline/road`](pipeline/road/README.md)) | A 6-degree-of-freedom trajectory for the drive, road-relative attitude, and a bird's-eye road mosaic |
| Masks ([`pipeline/masks`](pipeline/masks/README.md)) | Sky, road, vehicle, and person masks from Mask2Former Swin-L (Cityscapes panoptic) |
| Depth ([`pipeline/depth`](pipeline/depth/README.md)) | Metric, pose-conditioned depth from Depth Anything 3 (`DA3-LARGE-1.1`) |
| Ground atlas ([`pipeline/groundtex`](pipeline/groundtex/README.md)) | The road as a photographic texture on a height mesh |
| Splat scenes ([`pipeline/livemap`](pipeline/livemap/README.md), [`pipeline/stitch`](pipeline/stitch/README.md)) | Static surroundings fitted as 3D Gaussian splats by [`metalsplat`](https://github.com/tchauffi/metalsplat) on the Apple GPU through PyTorch MPS, published as streamed tiles |
| Movers ([`pipeline/movers`](pipeline/movers/README.md)) | Other vehicles tracked along smoothed tracks; the viewer draws clean stand-in models for them |
| Viewer ([`viewer`](viewer/README.md)) | three.js and Spark in the browser: streams tiles and plays the drive back from behind the ego car |

The generated chase view from upstream (`pipeline/genfill`, NVIDIA Difix3D) is not part of the Millbrae result; see [Limitations](#limitations).

## Demo

Full Geometry reconstruction of a 60-second night drive at the 101 S Millbrae offramp, run on an M6 Mac mini with 16 GB of unified memory.

| Measure | Result |
| --- | --- |
| Footage | 60 s, four `1280×960` cameras, night |
| Tier | Full Geometry (`--quality full`) |
| Wall time | 2 h 15 m |
| Machine | M6 Mac mini, 16 GB unified memory, PyTorch MPS + `metalsplat` |
| Tiles | 85 |
| Static splats | 3.06 million |
| Tracked movers | 52 |
| 4-camera self-calibration | 0.76–1.01 px RMS |

![Chase view at 5 seconds, HUD clock 9:51 PM](docs/media/modely-real-t5.0.png)

*Rendered chase view at 5 s of the Millbrae reconstruction, with the dark night sky and the 9:51 PM HUD clock.*

![Chase view at 15 seconds](docs/media/modely-real-t15.0.png)

*Rendered chase view at 15 s.*

![Close crop of the Model Y ego car](docs/media/modely-real-t5-crop.png)

*Close crop of the Pearl White pre-Juniper Model Y.*

| Media | Link |
| --- | --- |
| Demo video (60 s) | [docs/media/millbrae-full-60s-modely.mp4](docs/media/millbrae-full-60s-modely.mp4) |
| Chase view at 5 s | [docs/media/modely-real-t5.0.png](docs/media/modely-real-t5.0.png) |
| Chase view at 15 s | [docs/media/modely-real-t15.0.png](docs/media/modely-real-t15.0.png) |
| Ego car crop | [docs/media/modely-real-t5-crop.png](docs/media/modely-real-t5-crop.png) |

These files are rendered reconstructions. Raw dashcam clips, model weights, and GPS-bearing SEI or scene dumps are not included.

## Viewer and ego car

- **Night sky.** The viewer detects a night sky panorama and switches the sky dome, horizon, and car lighting to night, so the sky reads as dark rather than as a dimmed daytime sky.
- **HUD clock.** The HUD clock starts at 9:51 PM on 7 September 2026, matching the recording, and the Memory legend counts four cameras instead of six.
- **Model Y ego car.** `viewer/public/models/modely2023.glb` is a genuine pre-Juniper 2021–2023 Tesla Model Y in Pearl White, lit for night, with four wheel pivots (`wheel_fl`, `wheel_fr`, `wheel_rl`, `wheel_rr`) that roll with distance driven and steer the front wheels. It was prepared as the ego car and meshopt-compressed (`EXT_meshopt_compression`) from 18.2 MB to 8.28 MB. The upstream Model 3 stays as the stand-in for tracked traffic.

## What changed for four cameras

The upstream pipeline assumed six cameras and the two B-pillar lenses. The patches:

- Add [`pipeline/common/cams.py`](pipeline/common/cams.py), which selects the four-camera HW3 Model Y set by default (`front`, `back`, `left_repeater`, `right_repeater`). Set `RS_CAMS=6` to restore the six-camera HW4 set.
- Generalize hardcoded camera counts in ingest, calibration, poses, road, depth, photo, ground atlas, live map, stitch, and the runner so those stages follow the active camera list.
- Add time-shifted front-to-repeater calibration pairs, because the four-camera rig has no pillar cameras to link the front camera to the repeaters.
- Add [`pipeline/calib/build_prior_rig.py`](pipeline/calib/build_prior_rig.py), a Model Y HW3 prior rig used only as a fallback if a night bundle adjustment has too few cross-lens matches.
- Load `viewer/public/models/modely2023.glb` as the ego car, and keep the upstream Model 3 for clean traffic vehicles.
- Detect a night sky panorama and switch the sky dome, horizon, and car lighting to night.
- Set the HUD clock to 9:51 PM on 7 September 2026 and change the Memory legend from six cameras to four.
- Import `NC` in `pipeline/photo/live_v2.py`, which the four-camera edit used without importing.

The original upstream README is kept as [README-upstream.md](README-upstream.md).

## Limitations

- **Night depth.** At night the surroundings away from the headlights and streetlights are dark, so depth has a low signal-to-noise ratio there. Geometry is strongest on the lit road and weaker in the dark background.
- **Headlight glare.** Oncoming headlights and reflections bloom in the source frames and carry into the splats; there is no glare mask yet.
- **Difix3D memory.** The upstream generated chase view runs NVIDIA Difix3D, which needs about 14 GB on MPS in fp16. That does not fit comfortably beside the rest of the pipeline in 16 GB of unified memory, so the Millbrae demo is the splat reconstruction without the generative pass.
- **Not real time.** The 60-second night drive took 2 h 15 m of compute on the Mac mini.
- **One drive so far.** The four-camera path has been run on this one night recording. Daytime footage and six-camera clips are not yet tested on this fork.

## Roadmap

Planned next iterations for this project:

| Iteration | Goal |
| --- | --- |
| Daytime clips | Run the four-camera path on daytime footage and compare calibration, depth, and splat quality with the night result |
| Six-camera clips | Run HW4 six-camera recordings (`RS_CAMS=6`) through the same Apple Silicon path |
| Shadow-lift and glare-masking v3 | Lift detail in dark regions and mask headlight glare before depth and splat fitting |
| Cloud-GPU Difix | Run the Difix3D generated chase view on a cloud GPU, where its memory footprint is not limited by 16 GB of unified memory |

## Setup and run

Render on your Mac. Use the Mac mini. Do not render real footage on a cloud VM or a Linux bot box.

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

Unit tests, with no footage:

```sh
.venv/bin/python -m pipeline.run.unit_tests
```

`--allow-non-mac-render` is only for those tests. Do not use it to score or photograph a real drive.

An NVIDIA Linux path from upstream is described in [README-upstream.md](README-upstream.md) and [pipeline/cuda](pipeline/cuda/README.md). That path is not the render target for this fork. The Millbrae result above was produced on Apple Silicon.

## Repository layout

| Path | Contents |
| --- | --- |
| [`pipeline/`](pipeline/) | Ingest, calibration, poses, road, masks, depth, ground atlas, splat fitting, movers, and the runner |
| [`pipeline/common/cams.py`](pipeline/common/cams.py) | Four-camera or six-camera selection (`RS_CAMS`) |
| [`pipeline/run/`](pipeline/run/) | One-command, resumable runner (`drive.py`) |
| [`viewer/`](viewer/) | Browser viewer, including the Model Y ego car in [`viewer/public/models/`](viewer/public/models/) |
| [`deploy/`](deploy/) | Local viewer server |
| [`docs/media/`](docs/media/) | Rendered Millbrae demo video and stills |
| [`research/`](research/) | Upstream research notes |
| [`README-upstream.md`](README-upstream.md) | Original dashsplat README |
| [`THIRD_PARTY.md`](THIRD_PARTY.md) | Models, weights, and their licences |
| [`NOTICE`](NOTICE) | Licence notices and attribution |

## Licence and attribution

- **Code:** Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Upstream:** [R44VC0RP/dashsplat](https://github.com/R44VC0RP/dashsplat) by Ryan Vogel, commit `56c652f`. Copyright 2026 Ryan Vogel. The upstream author's images, videos, and documents remain CC BY 4.0, as stated in NOTICE.
- **Ego car model:** `viewer/public/models/modely2023.glb` is **"2021 Tesla Model Y"** by [tonielpro520](https://sketchfab.com/tonielpro520), [Sketchfab](https://sketchfab.com/3d-models/2021-tesla-model-y-59e2ead369984b1a85c800ff6cf6789d), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), sourced via [Franky-01/ModelYMate](https://github.com/Franky-01/ModelYMate). Modified for this project: prepared as the ego car with four wheel pivots, then meshopt-compressed. The Model Y design and Tesla names belong to Tesla, Inc.
- **Traffic car model:** `viewer/public/models/model3.glb` is **"2024 Tesla Model 3"** by RBLXSupercars, CC BY 4.0, from upstream dashsplat.
- Street names in `viewer/public/streets.json` are © OpenStreetMap contributors, ODbL.

This is an independent project. It is not affiliated with, endorsed by, or sponsored by Tesla, Inc.
