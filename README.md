# Tesla Reality View

Turns Tesla dashcam clips into a 3D reality view of the drive.

![HW4 chase view of a daytime drive](docs/media/hw4-chase-forward.gif)

*HW4 reconstruction, chase camera, generative fill.*

Render on your Mac. Real footage runs on Apple Silicon. This repository does not ship clips, a calibrated rig, or model weights.

## How it works

The inputs are the dashcam cameras plus the SEI telemetry Tesla writes into each frame. HW4 uses six cameras. HW3 uses four.

From there the pipeline:

1. Calibrates each lens and its pose on the car.
2. Solves the car's path.
3. Builds a road atlas.
4. Fits the static scene as 3D Gaussian splats, with depth.
5. Removes moving cars and draws stand-in models in their place.
6. Fills remaining gaps with a generative pass.

This project is built on Ryan Vogel's open-source [dashsplat](https://github.com/R44VC0RP/dashsplat).

## HW3 and HW4

### HW3

Four cameras: front, back, left repeater, right repeater. Each is 1280×960 at 36 fps. There are no B-pillar cameras.

Merged pull requests that fixed the four-camera path:

- [#1](https://github.com/akashnaren/tesla-reality-view/pull/1) opt-in night flat field on the ground atlas
- [#2](https://github.com/akashnaren/tesla-reality-view/pull/2) night recordings shown as night
- [#3](https://github.com/akashnaren/tesla-reality-view/pull/3) held-out photograph evaluation for the ground
- [#4](https://github.com/akashnaren/tesla-reality-view/pull/4) road, atlas, and vehicles published in one coordinate frame
- [#5](https://github.com/akashnaren/tesla-reality-view/pull/5) every camera's frames kept when SEI frame counters differ
- [#6](https://github.com/akashnaren/tesla-reality-view/pull/6) night atlas paint lock, side coverage, and glare handling
- [#7](https://github.com/akashnaren/tesla-reality-view/pull/7) 4-camera night seams, rear paint, and fresh calibration
- [#8](https://github.com/akashnaren/tesla-reality-view/pull/8) night atlas seams feathered, and clean-clone calibration fixed
- [#9](https://github.com/akashnaren/tesla-reality-view/pull/9) night lanes locked in the road frame; real renders only on the Mac mini
- [#10](https://github.com/akashnaren/tesla-reality-view/pull/10) held-out scores read photometry from the workspace
- [#15](https://github.com/akashnaren/tesla-reality-view/pull/15) pose and alignment made repeatable
- [#16](https://github.com/akashnaren/tesla-reality-view/pull/16) atlas cache key includes lane lock, repeater align, and the camera list

![HW3 chase view of a daytime drive](docs/media/hw3-chase-forward.gif)

*HW3 reconstruction, chase camera.*

### HW4

Six cameras: front, back, left pillar, right pillar, left repeater, right repeater. Front is 2896×1876. Each of the other five is 1448×938.

On the HW4 drive in this README:

- The front camera height was calibrated at 0.958 m. A constrained re-solve raised it to 1.45 m.
- Custom Model Y body masks replaced the upstream Model 3 masks on all six cameras.
- The road crossfall solve was ill-conditioned on a long straight heading. Least squares had a condition number of 38,746, and the offline roll reached 179.278° in absolute value. For this render the solve was regularized toward zero crossfall with road roll clamped to ±5°; that fix is not yet in this repository.

![HW4 reconstruction with other cars passing](docs/media/hw4-moving-traffic.gif)

*HW4 reconstruction, other cars passing.*

HW4 records six cameras at higher resolution, including the two pillar cameras. HW3 records four cameras at 1280×960 and has no pillar views. Both daytime reconstructions are shown above. The HW4 drive needed the height, mask, and crossfall fixes listed here.

## Results

Two separate daytime drives:

- [HW3 full video](https://drive.google.com/file/d/1wrJrFX9TF9QJ_LQ5OA2uNby5U-PCA5k6/view) — 59 s, 2560×720, 30 fps. Left half is the original front dashcam view; right half is the reconstruction.
- [HW4 full video](https://drive.google.com/file/d/1bUQ0fuMbEUmO9TkYo1sT9xeVeZQVzrxu/view) — 30 s, 1440×900, 30 fps, reconstruction only.

Known gaps that remain: road color seams, holes along the roadside, and building warp in the generative fill. That fill ran at 1024×640 and 15 fps because of memory limits.

## Run

1. Use an Apple Silicon Mac.
2. Put the clips in a folder. HW3: front, back, left repeater, right repeater. HW4: those four plus left and right pillar, with `RS_CAMS=6`.
3. From the repository root:

```sh
.venv/bin/python pipeline/run/drive.py run /path/to/clips --name my-drive
```

Add `--quality full` for the full tier. Unit tests, with no footage: `.venv/bin/python -m pipeline.run.unit_tests`.

The original upstream README is [README-upstream.md](README-upstream.md). Stage notes live under [`pipeline/`](pipeline/).

## Credits

- [dashsplat](https://github.com/R44VC0RP/dashsplat) by Ryan Vogel, the base for this project.
- Code: Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Ego car: [2021 Tesla Model Y](https://sketchfab.com/3d-models/2021-tesla-model-y-59e2ead369984b1a85c800ff6cf6789d) by tonielpro520, CC BY 4.0.
- Traffic car: 2024 Tesla Model 3 by RBLXSupercars, CC BY 4.0, from upstream dashsplat.

This is an independent project. It is not affiliated with, endorsed by, or sponsored by Tesla, Inc.
