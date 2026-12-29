"""Independent RootSIFT cross-lens/time links; never gate validation by the close reprojection."""

from .motion import *
from ..common.epipolar import epipolar_inliers, locked_rng, pair_seed
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

cv.setNumThreads(1)


def flann_index(train, seed):
    """Kd-tree built from a fixed seed. Search itself does not draw from the RNG."""
    with locked_rng(seed):
        return cv.flann_Index(train, dict(algorithm=1, trees=3))


def flann_ratio(query, index, ratio, checks):
    """Two-neighbour ratio test. FLANN returns squared L2, so the threshold is squared."""
    if len(query) == 0:
        return np.empty(0, int), np.empty(0, int)
    nn, ds = index.knnSearch(query, 2, params={"checks": checks})
    keep = np.flatnonzero(ds[:, 0] < ratio * ratio * ds[:, 1])
    return keep, nn[keep, 0]


def run():
    s, d, t, B, st = inputs()
    ix = s["ix"]
    kt = s["t"]
    ds = s["distance"]
    sel = [0]
    for k in range(1, len(ix)):
        j = sel[-1]
        dd = ds[k] - ds[j]
        v = d["speed"][ix[k]]
        if not s["stop"][k] and (
            dd >= np.clip(v * 0.26, 1.05, 4.2) or (dd > 0.55 and kt[k] - kt[j] > 0.85)
        ):
            sel.append(k)
    sel = np.array(sel)
    root = W / "wide"
    root.mkdir(exist_ok=True, parents=True)
    np.save(root / "select.npy", sel)
    cams = list(load_rig(RS / "calib/rig.json")[n] for n in NAMES)
    masks = [
        cv.resize(
            c.mask.astype("uint8") * 255,
            (1200, round(c.height * 1200 / c.width)),
            interpolation=cv.INTER_NEAREST,
        )
        for c in cams
    ]

    def get(i):
        dest = root / f"f{i:05d}.npz"
        if dest.exists():
            return
        q, c = divmod(i, NC)
        n = s["ns"][sel[q], c]
        im = cv.imread(
            str(D / "frames" / NAMES[c] / f"{n:06d}.jpg"),
            cv.IMREAD_REDUCED_GRAYSCALE_2 if cams[c].width >= 2400 else 0,
        )
        h, w = masks[c].shape
        im = cv.resize(im, (w, h), interpolation=cv.INTER_AREA)
        f = cv.SIFT_create(
            nfeatures=1600,
            contrastThreshold=0.016,
            edgeThreshold=12,
            enable_precise_upscale=True,
        )
        kp, dsc = f.detectAndCompute(im, masks[c])
        p = (np.array([x.pt for x in kp]) + 0.5) * [
            cams[c].width / w,
            cams[c].height / h,
        ]
        idx = np.sort(
            np.unique(np.round(2 * p).astype(int), axis=0, return_index=True)[1]
        )
        dsc = dsc[idx]
        dsc = np.rint(
            255 * np.sqrt(dsc / np.maximum(1, dsc.sum(1, keepdims=True)))
        ).astype("uint8")
        np.savez(dest, p=p[idx].astype("f"), d=dsc)

    print("wide frames", len(sel), flush=True)
    list(ThreadPoolExecutor(12).map(get, range(NC * len(sel))))
    print("wide features ready", flush=True)
    pairs = defaultdict(set)

    def add(i, j):
        if (
            i != j
            and 0 <= j < NC * len(sel)
            and abs(kt[sel[i // NC]] - kt[sel[j // NC]]) < 12
        ):
            a, b = sorted((i, j))
            pairs[b].add(a)

    cross_pairs = (
        [
            (0, 2, [0, 1, 3, 6, 10, 15]),
            (0, 3, [0, 1, 3, 6, 10, 15]),
            (0, 4, [2, 5, 9, 14]),
            (0, 5, [2, 5, 9, 14]),
            (2, 4, [-1, 0, 1, 3, 6]),
            (3, 5, [-1, 0, 1, 3, 6]),
            (4, 1, [-1, 0, 1, 3, 7]),
            (5, 1, [-1, 0, 1, 3, 7]),
            (2, 1, [2, 5, 9]),
            (3, 1, [2, 5, 9]),
        ]
        if NC == 6
        else [
            (0, 2, [0, 1, 2, 5, 9, 14]),
            (0, 3, [0, 1, 2, 5, 9, 14]),
            (2, 1, [-1, 0, 1, 3, 7]),
            (3, 1, [-1, 0, 1, 3, 7]),
            (0, 1, [3, 6, 10, 15]),
            (2, 3, [-1, 0, 1]),
        ]
    )
    for q in range(len(sel)):
        for c in range(NC):
            for off in [1, 2, 4]:
                add(NC * q + c, NC * (q + off) + c)
        for a, b, offs in cross_pairs:
            for off in offs:
                add(NC * q + a, NC * (q + off) + b)
    # Descriptors are compact uint8 while idle. Float conversion is local to each match.
    P = []
    F = []
    for i in range(len(sel) * NC):
        with np.load(root / f"f{i:05d}.npz") as f:
            P.append(f["p"])
            F.append(f["d"])

    def group(j):
        dest = root / f"m{j:05d}.npz"
        if dest.exists():
            return
        m = {}
        if len(F[j]) < 2:
            np.savez(dest, **m)
            return
        idx = flann_index(F[j].astype("f"), pair_seed(j))
        for i in sorted(pairs[j]):
            a, b = flann_ratio(F[i].astype("f"), idx, 0.75, 20)
            if len(a) < 9:
                continue
            ok = epipolar_inliers(P[i][a], P[j][b], 3, 0.996, 650, seed=pair_seed(i, j))
            if ok is not None:
                m[str(i)] = np.stack((a[ok], b[ok]), -1).astype("uint16")
        np.savez(dest, **m)

    list(ThreadPoolExecutor(14).map(group, sorted(pairs)))
    print("wide pair matches ready", flush=True)
    # Feature-index union: reject contradictory observations from the same image.
    parent = {}
    views = {}
    edges = []
    for j in sorted(pairs):
        with np.load(root / f"m{j:05d}.npz") as f:
            for key in f.files:
                edges.append((int(key), j, f[key]))
    edges.sort(
        key=lambda z: (z[0] % NC != z[1] % NC, abs(z[0] // NC - z[1] // NC), -len(z[2]))
    )

    def rootid(i):
        while i in parent:
            i = parent[i]
        return i

    for i, j, a in edges:
        for u, v in zip(
            (a[:, 0].astype(int) + 2048 * i).tolist(),
            (a[:, 1].astype(int) + 2048 * j).tolist(),
        ):
            x, y = rootid(u), rootid(v)
            if x == y:
                continue
            sx = views.get(x, {i})
            sy = views.get(y, {j})
            if not sx.isdisjoint(sy):
                continue
            if len(sx) < len(sy):
                x, y = y, x
                sx, sy = sy, sx
            parent[y] = x
            sx.update(sy)
            views[x] = sx
            views.pop(y, None)
    good = {
        x: [x]
        for x, vs in views.items()
        if len(vs) >= 4 and len({z % NC for z in vs}) > 1
    }
    for i in parent:
        j = rootid(i)
        if j in good:
            good[j].append(i)
    tr = list(good.values())
    ids = np.repeat(np.arange(len(tr)), [len(v) for v in tr])
    n = np.concatenate([sorted(v) for v in tr])
    im = n // 2048
    p = np.vstack([np.pad(x, ((0, 2048 - len(x)), (0, 0))) for x in P])[n]
    np.savez(
        W / "cross-tracks.npz",
        id=ids.astype("i"),
        k=sel[im // NC].astype("i"),
        cam=(im % NC).astype("uint8"),
        uv=p,
    )
    print("cross-landmarks", len(tr), "obs", len(n), flush=True)


if __name__ == "__main__":
    run()
