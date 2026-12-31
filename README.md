# Tesla Reality View

Turns Tesla dashcam clips into a 3D reality view of the drive.

![HW4 chase view of a daytime drive](docs/media/hw4-chase-forward.gif)

## How it works

The inputs are the dashcam camera footage plus the SEI telemetry Tesla writes into each frame.

From there the pipeline:

1. Calibrates each camera on the car.
2. Determine the car's path.
3. Builds a road plane.
4. Fits the static scene as 3D Gaussian splats.
5. Fills remaining gaps with a generative pass.

## Hardware 3 and Hardware 4

### HW3

There are 4 cameras: front, back, left repeater, right repeater. There are no B-pillar camera footage due to HW3 limiatations.

![HW3 chase view of a daytime drive](docs/media/hw3-chase-forward.gif)

### HW4

There are 6 cameras: front, back, left pillar, right pillar, left repeater, right repeater.

![HW4 reconstruction with other cars passing](docs/media/hw4-moving-traffic.gif)

## Results

Two separate daytime drives:

- [HW3 full video](https://drive.google.com/file/d/1wrJrFX9TF9QJ_LQ5OA2uNby5U-PCA5k6/view) — 59 s, 2560×720, 30 fps. Left half is the original front dashcam view; right half is the reconstruction.
- [HW4 full video](https://drive.google.com/file/d/1bUQ0fuMbEUmO9TkYo1sT9xeVeZQVzrxu/view) — 30 s, 1440×900, 30 fps, reconstruction only.

## Run

1. Use an Apple Silicon Mac.
2. Put the clips in a folder. HW3: front, back, left repeater, right repeater. HW4: those four plus left and right pillar, with `RS_CAMS=6`.
3. From the repository root:
