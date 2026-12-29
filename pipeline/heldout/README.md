# Held-out photographs

Render on your Mac. Score a real drive on the Mac mini. `evaluate` exits off Apple Silicon macOS unless the unit-test override is set. `selftest` uses that override because it builds a synthetic road.

Builds the ground without some blocks of photographs, draws it into exactly those photographs, and reports
where it is wrong and what kind of error it is.

```bash
export RS_HOLDOUT=2.5:0.5:2.25          # every 2.5 s, 0.5 s long, first block at 2.25 s
PYTHONPATH=$PWD python pipeline/run/drive.py run CLIPS --name X --quality preview --rig stored
cd work/drives/X/<key>
python -m pipeline.heldout.evaluate --out /private/report
python -m pipeline.heldout.evaluate --out /private/report --baseline /private/main-report/summary.json
python -m pipeline.heldout.selftest     # no footage: checks the scores against injected errors
```

Score `main` and the branch on the same Mac mini, with the same clips, rig mode and `RS_HOLDOUT`. Pass the main `summary.json` as `--baseline` so the delta is not a cloud-versus-Mac comparison.

`RS_HOLDOUT` removes the blocks, for every camera at once, from the photometric fit, the ground splats and the
atlas. Poses, masks and the rig still see those frames, so this scores appearance and surface geometry, not
pose generalisation. The evaluator stops if a held-out frame is among the atlas sources. Unset, the pipeline's
output is unchanged.

Regions, each per camera, per block and overall (`summary.json`, `frames.json`):

- `road_path`: road within 1.9 m of the driven line, up to 40 m away
- `road_beside`: the rest of the road
- `upright`: neither road, sky nor a movable object. Only object splats can cover it, so give `--scene`
  (and `--raster`, built from `pipeline/livemap/raster.cpp`) to score them; a preview scene has none.

| Field | Meaning |
| --- | --- |
| `log_rms` | RMS of log(photo / drawn), after the pipeline's own exposure correction |
| `lit_rms` | the same after one fixed light pattern per camera, fitted on training frames only. Compare lighting changes with this: a photograph contains its own lamp falloff, a good atlas should not |
| `broad_rms`, `detail_rms` | `log_rms` split at about 4 % of the image width: light, against paint, texture and blur |
| `extra_light`, `missing_light` | share of pixels where the photo is over 1.5x brighter or darker than drawn: headlight pools, indicators, shadows |
| `coverage`, `clipped` | share drawn at all, share of the photograph that is saturated |
| `paint` | displacement of markings on 2.56 m road patches. A lone straight line only shows movement across itself |
| `seams` | brightness step where the source photograph changes, next to the same step inside one photograph |
| `banding` | along-road bands, and the trench: the car's own strip against the road beside it, per second. `trench_pct` includes lane markings in the road beside; `lane_left_pct` and `lane_right_pct` leave them out |
| `height` | drawn mesh against each moment's fitted road plane, and against the ground splats |

Reports hold numbers and frame times only. `--panels` writes images of the footage: keep those private.
