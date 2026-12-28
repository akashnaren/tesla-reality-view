# Six-camera calibration

From the Model 3 dashcam frames and telemetry, estimate a metric rig, rectify each lens, and validate against disjoint frames and a visual-only drive segment. Results and limitations for this drive are in [REPORT.md](REPORT.md).

On anomastudio, run from the Reality Splat root:

```sh
# Once: C++17 toolchain, Ceres sparse CPU backend and CMake.
brew install ceres-solver cmake
# Uses the project's existing Python 3.12, NumPy, SciPy and OpenCV.
bash pipeline/calib/run.sh
```

The default root is `$HOME/dev/reality-splat`; override with `RS`. Inputs: `data/drive/{frames,cams,meta.json,timeline.npz}`. Intermediates and compiled solver: `work/calib/`. Features/pairs are cached for this drive and selection; use a fresh work root for different frames or mask geometry. The final products are `calib/rig.json`, six byte masks, `calib/report.md`, and `calib/debug/`. No neural weights or GPU are used. BA defaults to 14 threads; override with `BA_THREADS`.

1. `features.py` samples moving windows on the shared clock, masks bodywork and builds RootSIFT tracks across cameras and time. Split-only pairs restore sequential coverage when every other keyframe is removed.
2. `solve.py` initializes metric points and runs `ba.cpp`, maximizing image consistency while allowing small 6-DoF corrections to the telemetry trajectory. The same solver fits two independent image subsets.
3. `ground.py` and `align.py` estimate road height from a photometric sweep, vehicle heading from translation, lateral centre from the side mounts, and axle location from turns subject to the rear overhang bound.
4. `scale.py` freezes the rig, discards telemetry poses and speeds, and reconstructs an unseen departure twice from arbitrary initial spacings. Telemetry is only the comparison standard, not a scale input to those solves.
5. `deliver.py` writes the PLAN schema, native-resolution fit and uncertainty tables, masked rectifications, and cross-lens overlays with the target lens excluded from triangulation.

## Short four-camera drives

Without an installed rig, the default run solves one with the steps above, saves it in `calib/` for every later drive, and does not test it. `--rig calibrate` tests its result, never touches `calib/`, and solves again for each drive.

It calibrates the front, back and repeater cameras from one short drive:

```sh
.venv/bin/python pipeline/run/drive.py run /path/to/clips --name my-drive --rig calibrate
```

It needs the solver (`work/calib/build/rig_ba`, built by the two `cmake` lines in `run.sh`) and about 100 m of driving with at least 15° of turning. No GPU or weights.

1. `short.py` picks a frame about every metre and keeps the last 18 m of driving out of the fit.
2. It starts from the generic HW3 lenses in `solve.py`. The telemetry heading lags the car in turns, which biases focal lengths, so it solves three times and redraws the path from the odometer and the image heading in between.
3. It fits every other frame on its own, twice, to see how far the answer moves.
4. `evidence.py` predicts points on the held-out road two ways: from another camera, and from the camera's own other frames along a path solved without that camera. The second test exists because the front lens shares almost no view with the others.

| Confidence | Meaning |
|---|---|
| high | Both tests have enough points and are within the limit |
| medium | Only one test has enough points, and it is within the limit |
| low | A test with enough points is over the limit. The rig is used, with a warning |
| none | Neither test has enough points, one shows the rig is wrong, or the two half-fits disagree |

The median error should stay within 3 px (front 5 px), where the stored-rig check warns too, and means a wrong rig above 4.7 px (front 7.9 px). A test needs at least 30 points seen by another camera, or 100 of the camera's own. The half-fits must agree within 3% focal length, 20 cm between cameras and 1° of viewing direction, and within 30 cm on where the rear axle is. The distance the cameras measure must be within 6% of the odometer. The rig is used only if no camera is at "none". Otherwise the runner prints why and tries the installed rig, then the nominal one. If the held-out frames could be prepared, a fallback is scored on them too: one that is wrong, or that cannot be scored, is refused. The run stops when none is left; `--rig stored` still uses the installed rig as it is. A drive too short to test anything gets the fallback unchecked, with a warning; the nominal rig can be far off, so later stages may stop on it, and a scene built from it is only a smoke test.

The receipt is `work/calib/verification.json` in the drive's workspace. `short_selftest.py` checks all of this without footage, on an invented street and rig.
