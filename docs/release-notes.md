# Release notes

This file records known held-out results.

## Night lane lock (main `3694e2d`)

Held-out Mac mini scores after the night lane-lock merge, compared with the previous main. These slight regressions are known.

| Measure | Previous main | Current main |
| --- | --- | --- |
| Left-repeater paint | 11.79 cm | 12.46 cm |
| Back\|back seam | 13.38% | 13.39% |
| Paint median | 7.00 cm | 7.17 cm (waived) |

Right-repeater paint is unchanged at 7.59 cm and missed its target. The front|back seam is 16.09%, still short of 15.63%.

## Atlas cache key

The default atlas cache key now includes lane lock, repeater align, and the camera list, even when those flags are unset. A resume of an existing cache therefore rebuilds the atlas once. Each later stage key includes the atlas result, so the stages after the atlas rebuild once as well. Stages before the atlas keep their keys. The next resume caches again.
