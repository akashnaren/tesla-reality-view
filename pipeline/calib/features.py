"""Select synchronized keyframes, apply measured body masks, and extract/match RootSIFT."""

import os, sys, json, itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np

cv.setNumThreads(1)
RS = Path(os.getenv("RS", ".")).resolve()
DATA = RS / "data/drive"
W = RS / "work/calib"
OUT = RS / "calib"
from pipeline.common.cams import CAMS, NC
from pipeline.common.epipolar import epipolar_inliers, pair_seed


# World-valid polygons in the 600x389 temporal median contact sheets. At the back
# both boundaries are car/camera housing, not the limits of a rectangular sensor.
def masks():
    meta = json.load(open(DATA / "meta.json"))
    (OUT / "masks").mkdir(exist_ok=True, parents=True)
    for cam in CAMS:
        w, h = meta["sizes"][cam]
        m = np.full((h, w), 255, np.uint8)
        poly = lambda ps, color: cv.fillPoly(
            m, [np.rint(np.array(ps) * [w / 600, h / 389]).astype(np.int32)], color
        )
        if cam == "back":
            m[:] = 0
            poly(
                [
                    (4, 177),
                    (12, 146),
                    (28, 119),
                    (50, 91),
                    (80, 63),
                    (115, 40),
                    (154, 21),
                    (204, 7),
                    (234, 3),
                    (360, 3),
                    (400, 10),
                    (443, 27),
                    (486, 50),
                    (524, 78),
                    (551, 106),
                    (574, 138),
                    (590, 177),
                    (595, 208),
                    (595, 245),
                    (578, 270),
                    (546, 288),
                    (512, 301),
                    (460, 312),
                    (404, 322),
                    (347, 326),
                    (285, 328),
                    (230, 324),
                    (175, 316),
                    (125, 305),
                    (76, 293),
                    (43, 281),
                    (20, 267),
                    (5, 247),
                ],
                255,
            )
        elif cam == "left_repeater":
            poly(
                [
                    (0, 0),
                    (151, 0),
                    (136, 8),
                    (46, 7),
                    (8, 44),
                    (19, 84),
                    (37, 150),
                    (39, 240),
                    (52, 316),
                    (68, 389),
                    (0, 389),
                ],
                0,
            )
        elif cam == "right_repeater":
            poly(
                [
                    (600, 0),
                    (447, 0),
                    (460, 17),
                    (479, 24),
                    (545, 14),
                    (569, 12),
                    (594, 39),
                    (594, 70),
                    (569, 148),
                    (568, 237),
                    (549, 389),
                    (600, 389),
                ],
                0,
            )
        elif cam == "left_pillar":
            poly([(600, 328), (595, 351), (580, 373), (556, 389), (600, 389)], 0)
        elif cam == "right_pillar":
            poly([(0, 325), (8, 350), (21, 370), (44, 389), (0, 389)], 0)
        elif cam == "front":
            poly(
                [(0, 380), (115, 384), (260, 387), (440, 385), (600, 378), (600, 389), (0, 389)], 0
            )
            if w <= 1400:
                band = max(3, int(round(h * 30 / 960)))
                m[:band] = 0
                m[-band:] = 0
        m[:3] = 0
        m[-3:] = 0
        m[:, :3] = 0
        m[:, -3:] = 0
        cv.imwrite(str(OUT / "masks" / f"{cam}.png"), m)


def select():
    tl = np.load(DATA / "timeline.npz")
    rows = [json.load(open(DATA / "cams" / f"{c}.json")) for c in CAMS]
    ts = [np.array([r["t"] for r in rr]) for rr in rows]
    frames = []
    dur = float(tl["t"][-1] - tl["t"][0])
    if dur < 120.0:
        segs = [
            (0.0, 10.0, 1.1),
            (10.0, 22.0, 0.85),
            (33.0, 44.0, 0.85),
            (44.0, 52.0, 1.1),
            (52.0, max(53.0, dur - 0.5), 1.1),
        ]
    else:
        segs = [
            (0, 4, 0.7),
            (82, 94, 0.85),
            (95, 104, 1.05),
            (104.1, 111.4, 1.15),
            (318.5, 325, 1.7),
            (231.6, 235.4, 0.85),
        ]
    for s, (a, b, spacing) in enumerate(segs):
        last = None
        for i in np.flatnonzero((tl["t"] >= a) & (tl["t"] < b) & (tl["speed"] > 0.5)):
            xy = np.array([tl["x"][i], tl["y"][i]])
            t = tl["t"][i]
            if last is not None and np.linalg.norm(xy - last) < spacing:
                continue
            inds = [np.argmin(abs(tt - t)) for tt in ts]
            offsets = [float(tt[j] - t) for tt, j in zip(ts, inds)]
            if max(abs(x) for x in offsets) > 0.02:
                continue
            frames.append(
                dict(
                    t=float(t),
                    seg=s,
                    xy=xy.tolist(),
                    yaw=float(tl["yaw"][i]),
                    ns=[r[j]["n"] for r, j in zip(rows, inds)],
                    dt=offsets,
                )
            )
            last = xy
    W.mkdir(exist_ok=True, parents=True)
    json.dump(frames, open(W / "frames.json", "w"))
    return frames


def extract(item):
    k, c, n = item
    dest = W / "features" / f"{k:03d}_{c}.npz"
    if dest.exists():
        return
    im = cv.imread(str(DATA / "frames" / CAMS[c] / f"{n:06d}.jpg"), 0)
    mask = cv.imread(str(OUT / "masks" / f"{CAMS[c]}.png"), 0)
    scale = 0.72 if (c == 0 and im.shape[1] >= 2000) else 1.0
    im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA) if scale != 1 else im
    mask = cv.resize(mask, (im.shape[1], im.shape[0]), interpolation=cv.INTER_NEAREST)
    sift = cv.SIFT_create(
        nfeatures=3000, contrastThreshold=0.016, edgeThreshold=12, enable_precise_upscale=True
    )
    kp, ds = sift.detectAndCompute(im, mask)
    p = (np.array([k.pt for k in kp]) + 0.5) / scale  # COLMAP pixel centres
    uniq = np.sort(np.unique(np.round(p * 2).astype(int), return_index=True, axis=0)[1])
    ds = ds[uniq]
    ds = np.rint(255 * np.sqrt(ds / (ds.sum(1, keepdims=True) + 1e-9))).astype(np.uint8)
    np.savez(dest, p=p[uniq].astype("f"), d=ds)


def pairs(fr):
    adjacent = (
        [(0, 2), (0, 3), (2, 4), (3, 5), (1, 4), (1, 5), (1, 2), (1, 3), (2, 3), (4, 5)]
        if NC == 6
        else [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)]
    )
    out = set()
    for k, f in enumerate(fr):
        for step in [1, 2, 3, 5, 8]:
            j = k + step
            if j >= len(fr) or fr[j]["seg"] != f["seg"]:
                continue
            for c in range(NC):
                out.add((k * NC + c, j * NC + c))
        for l, r in adjacent:
            for step in [-12, -8, -5, -2, 0, 2, 5, 8, 12]:
                j = k + step
                if not 0 <= j < len(fr) or fr[j]["seg"] != f["seg"]:
                    continue
                out.add(tuple(sorted((k * NC + l, j * NC + r))))
    return sorted(out)


def match(fr, split=False):
    # Process one target at a time so each FLANN index is built only once.
    allpairs = pairs(fr)
    dest = W / ("matches-split" if split else "matches")
    if split:
        needed = set()
        max_seg = max(r["seg"] for r in fr)
        for parity in (0, 1):
            ix = [k for k in range(parity, len(fr), 2) if fr[k]["seg"] < max_seg]
            ff = [fr[k] for k in ix]
            needed.update((ix[i // NC] * NC + i % NC, ix[j // NC] * NC + j % NC) for i, j in pairs(ff))
        allpairs = sorted(needed.difference(allpairs))
    groups = {}
    for i, j in allpairs:
        groups.setdefault(j, []).append(i)
    F = []
    for k in range(len(fr)):
        for c in range(NC):
            f = np.load(W / "features" / f"{k:03d}_{c}.npz")
            F.append((f["p"], f["d"].astype("f")))

    def group(item):
        j, ii = item
        fp = dest / f"{j:05d}.npz"
        if fp.exists():
            return
        matcher = cv.BFMatcher(cv.NORM_L2)
        dic = {}
        for i in sorted(ii):
            if len(F[i][1]) == 0 or len(F[j][1]) < 2:
                continue
            knn = matcher.knnMatch(F[i][1], F[j][1], k=2)
            ratio = 0.75 if i % NC == j % NC else 0.77
            ids, v = [], []
            for pair in knn:
                if len(pair) < 2:
                    continue
                best, second = pair
                if best.distance < ratio * second.distance:
                    ids.append(best.queryIdx)
                    v.append(best.trainIdx)
            ids = np.asarray(ids, int)
            v = np.asarray(v, int)
            if len(ids) < 9:
                continue
            # Local epipolar test on raw coordinates is intentionally permissive for fisheye; true geometry is tested after unprojection.
            good = epipolar_inliers(
                F[i][0][ids], F[j][0][v], 3.5, 0.997, 600, seed=pair_seed(i, j)
            )
            if good is not None:
                dic[str(i)] = np.column_stack((ids[good], v[good])).astype(np.int32)
        np.savez(fp, **dic)

    dest.mkdir(exist_ok=True)
    list(ThreadPoolExecutor(14).map(group, sorted(groups.items())))


if __name__ == "__main__":
    if "--splits-only" in sys.argv:
        match(json.load(open(W / "frames.json")), True)
        sys.exit(0)
    masks()
    fr = select()
    print("keyframes per window", np.bincount([r["seg"] for r in fr]), flush=True)
    (W / "features").mkdir(exist_ok=True)
    list(
        ThreadPoolExecutor(12).map(
            extract, [(k, c, n) for k, f in enumerate(fr) for c, n in enumerate(f["ns"])]
        )
    )
    print("features complete", flush=True)
    match(fr)
    match(fr, True)
    print("matching complete", flush=True)
