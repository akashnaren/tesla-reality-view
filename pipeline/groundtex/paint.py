"""Line up the atlas photographs on their road paint, all at once.

Night asphalt has no texture to track, so pairwise registration leaves most photographs where the poses put them
and lane lines step sideways at every cut. Here every overlapping pair is compared on its markings, and one sparse
robust least-squares problem finds small pose corrections that explain all the comparisons together:

    correction(photograph) = car(time) + camera

`car` varies smoothly in time and is shared by the four cameras; `camera` is one constant per camera. Each has six
terms: position ahead and left, heading, pitch, roll and height above the road. A lone line only counts across itself;
dash ends, arrows and letters also fix the position along the road. Nothing is bent: each photograph moves as a whole,
so a line that really shifts sideways keeps its shape.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

CELL = 0.04  # metres per texel of the coarse photographs
SIDE = 48  # template size, 1.92 m
STRIDE = 32
VALID = 0.8  # share of a template that its photograph must show
REACH = 25  # search radius, 1 m: a quarter degree of pitch moves the road 15 m ahead by half a metre
TERMS = 6


def markings(rgb, valid):
    """Local contrast of log brightness: paint and arrows stay, light falloff goes."""
    v = np.log(cv.cvtColor(rgb, cv.COLOR_BGR2GRAY).astype("f") + 4)
    w = valid.astype("f")
    blur = lambda s: cv.GaussianBlur(v * w, (0, 0), s) / np.maximum(cv.GaussianBlur(w, (0, 0), s), 1e-3)
    return np.where(valid, blur(1.0) - blur(7.0), 0).astype("f2")


def compare(a, b):
    """Paint patches seen by both photographs: centre, displacement a-b (m), information (2x2), score."""
    (xa, ya, wa, ha), ma, va = a
    (xb, yb, wb, hb), mb, vb = b
    # Cuts often fall near the end of what a photograph shows, so the search may run past its edge.
    ma, va = (np.pad(v, REACH) for v in (ma, va))
    x0, y0 = max(xa, xb), max(ya, yb)
    x1, y1 = min(xa + wa, xb + wb) - SIDE, min(ya + ha, yb + hb) - SIDE
    out = []
    for y in range(-(-y0 // STRIDE) * STRIDE, y1 + 1, STRIDE):
        for x in range(-(-x0 // STRIDE) * STRIDE, x1 + 1, STRIDE):
            sb = np.s_[y - yb : y - yb + SIDE, x - xb : x - xb + SIDE]
            t = mb[sb].astype("f")
            if t.max() < 0.3 or vb[sb].mean() < VALID:
                continue
            sa = np.s_[y - ya : y - ya + SIDE + 2 * REACH, x - xa : x - xa + SIDE + 2 * REACH]
            s = ma[sa].astype("f")
            if s.max() < 0.3 or va[sa].mean() < VALID - 0.2:
                continue
            c = cv.matchTemplate(s, t, cv.TM_CCOEFF_NORMED)
            k = np.arange(-REACH, REACH + 1)
            near = c - 0.1 * (k[None] ** 2 + k[:, None] ** 2) / REACH**2  # a lone line may not slide along itself
            j, i = np.unravel_index(near.argmax(), near.shape)
            if c[j, i] < 0.6 or min(i, j) == 0 or max(i, j) == 2 * REACH:
                continue
            peak = lambda l, m, r: 0.5 * (l - r) / min(l - 2 * m + r, -1e-6)
            dx = i - REACH + np.clip(peak(near[j, i - 1], near[j, i], near[j, i + 1]), -0.5, 0.5)
            dy = j - REACH + np.clip(peak(near[j - 1, i], near[j, i], near[j + 1, i]), -0.5, 0.5)
            gy, gx = np.gradient(t)
            J = np.array([[(gx * gx).mean(), (gx * gy).mean()], [(gx * gy).mean(), (gy * gy).mean()]])
            out.append([(x + SIDE / 2) * CELL, (y + SIDE / 2) * CELL, dx * CELL, dy * CELL, *J.ravel(), c[j, i]])
    return np.array(out).reshape(-1, 9)


def basis(tr, cam, t, xy):
    """Ground displacement (m) per unit of each term, world axes, for points on the road: (n, 2, 6)."""
    T = tr.T_world_ego(t)
    n, h = tr.ground_plane(t)
    ahead = T[:2, 0] / np.linalg.norm(T[:2, 0])
    left = np.array([-ahead[1], ahead[0]])
    o = cam.T_ego_cam[:3, 3]
    H = float(n @ o + h)
    q = np.asarray(xy, float).reshape(-1, 2) - T[:2, 3]
    X, Y = q @ ahead, q @ left
    x, y = X - o[0], Y - o[1]
    one, nil = np.ones_like(X), np.zeros_like(X)
    along = [one, nil, -Y, (x * x + H * H) / H, x * y / H, x / H]
    across = [nil, one, X, x * y / H, (y * y + H * H) / H, y / H]
    return np.stack([ahead, left], 1) @ np.stack([np.stack(along, -1), np.stack(across, -1)], 1)


def shift(tr, cam, t, terms, xy):
    """Where the photograph shows the ground point xy, minus xy."""
    xy = np.asarray(xy, float)
    return (basis(tr, cam, t, xy) @ np.asarray(terms)).reshape(xy.shape)


# One standard deviation of each term, for the car at one moment and for a camera's constant.
CAR = np.array([0.10, 0.15, np.radians(0.8), np.radians(0.4), np.radians(0.5), 0.05])
CAMERA = np.array([0.03, 0.03, np.radians(0.5), np.radians(0.3), np.radians(0.5), 0.03])
KNOT = 0.1  # seconds
RATE = 2.0  # car terms may change by this many standard deviations per root second
NOISE = 0.03  # metres; matches further off than this lose influence
ROUNDS = 15
CROWD = 4.0  # metres: matches of one camera pair inside such a square of road
EVIDENCE = 3  # count together as at most this many
PASSES = 3  # match again after the first solution: larger offsets come into reach, false matches drop out


def solve(rows, matches, tr, rig, cams, use=None):
    """Six terms per photograph. `matches`: photograph a, photograph b, then a row of compare()."""
    a, b = matches[:, 0].astype(int), matches[:, 1].astype(int)
    p, d, J = matches[:, 2:4], matches[:, 4:6], matches[:, 6:10].reshape(-1, 2, 2)
    w, V = np.linalg.eigh(J)
    # Two scalar equations per match: across the marking, and along it only as far as its shape fixes that.
    axes = np.stack([V[:, :, 1], V[:, :, 0] * np.sqrt(np.maximum(w[:, 0], 0) / w[:, 1])[:, None]], 1)
    t = np.array([r["t"] for r in rows])
    cam = np.array([cams.index(r["cam"]) for r in rows])
    t0 = t.min()
    knots = int(np.ceil((t.max() - t0) / KNOT)) + 2
    size = (knots + len(cams)) * TERMS
    m = len(matches)
    I, K, X = [], [], []
    for photo, sign in ((a, 1), (b, -1)):
        G = np.zeros((m, 2, TERMS))
        for u in np.unique(photo):
            s = photo == u
            G[s] = sign * axes[s] @ basis(tr, rig[rows[u]["cam"]], t[u], p[s])
        g = (t[photo] - t0) / KNOT
        k = g.astype(int)
        for column, scale in ((k, CAR * (1 - g + k)[:, None]), (k + 1, CAR * (g - k)[:, None]), (knots + cam[photo], CAMERA)):
            X.append((G * np.broadcast_to(scale, (m, TERMS))[:, None]).ravel())
            K.append(np.broadcast_to((column[:, None] * TERMS + np.arange(TERMS))[:, None], (m, 2, TERMS)).ravel())
            I.append(np.broadcast_to(np.arange(2 * m).reshape(m, 2, 1), (m, 2, TERMS)).ravel())
    A = coo_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(K))), shape=(2 * m, size)).tocsr()
    y = np.einsum("mij,mj->mi", axes, d).ravel()
    n = (knots - 1) * TERMS
    walk = diags([np.ones(n), -np.ones(n)], [0, TERMS], shape=(n, size)) / (RATE * np.sqrt(KNOT))
    prior = (walk.T @ walk + diags(np.r_[np.full(knots * TERMS, KNOT), np.ones(len(cams) * TERMS)])).tocsc()
    # Many pairs repeat the same evidence about one piece of road; without a cap the driven lane outvotes the sides.
    _, where, crowd = np.unique(np.c_[cam[a], cam[b], np.floor(p / CROWD)], axis=0, return_inverse=True, return_counts=True)
    share = np.minimum(1, EVIDENCE / crowd[where.ravel()])
    base = np.repeat((np.ones(m) if use is None else use) * share, 2) / NOISE**2
    z = np.zeros(size)
    for step in range(ROUNDS):
        res = (y - A @ z).reshape(m, 2)
        s = max(NOISE, 0.6 * 0.6**step)
        robust = (1 / (1 + res**2 / s**2)).ravel()  # a match may be wrong along the road and still right across it
        N = A.T @ diags(base * robust) @ A + prior
        z = splu(N.tocsc()).solve(A.T @ (base * robust * y))
    z = z.reshape(-1, TERMS)
    g = (t - t0) / KNOT
    k = g.astype(int)
    f = (g - k)[:, None]
    terms = (z[k] * (1 - f) + z[k + 1] * f) * CAR + z[knots + cam] * CAMERA
    left = (y - A @ z.ravel()).reshape(m, 2)[:, 0]
    return terms, dict(before=np.abs(y.reshape(m, 2)[:, 0]), after=np.abs(left), camera=z[knots:] * CAMERA, car=z[:knots] * CAR, start=float(t0))


def matched(chunks, workers):
    seen = [(c[0], markings(c[1], c[2] > 0), c[2] > 0) for c in chunks]
    box = np.array([s[0] for s in seen])
    pairs = []
    for a in range(1, len(seen)):
        lo, hi = np.maximum(box[a, :2], box[:a, :2]), np.minimum(box[a, :2] + box[a, 2:], box[:a, :2] + box[:a, 2:])
        pairs += [(a, int(b)) for b in np.flatnonzero(np.all(hi - lo > SIDE, axis=1))]
    with ThreadPoolExecutor(workers) as ex:
        found = list(ex.map(lambda q: compare(seen[q[0]], seen[q[1]]), pairs))
    return np.concatenate([np.zeros((0, 11))] + [np.c_[np.tile(q, (len(f), 1)), f] for q, f in zip(pairs, found)])


def predicted(fit, cams, cam, t):
    """The terms a photograph would get at time t, from a finished fit, whether or not it was part of it."""
    car = np.array(fit["car"])
    x = fit["start"] + fit["knot"] * np.arange(len(car))
    return np.array([np.interp(t, x, v) for v in car.T]) + fit["camera"][cam]


def register(rows, draw, tr, rig, cams, workers=4):
    """Set r["paint"] on every row. `draw(rows)` yields the coarse photographs as (box, rgb, quality, ...)."""
    fit = None
    for _ in range(PASSES):
        m = matched(draw(rows), workers)
        if len(m) < 20:
            return dict(matches=len(m))
        if fit is not None:
            # Photographs were drawn already corrected: add that back, so each pass solves for the whole offset.
            for side, sign in ((0, 1), (1, -1)):
                for u in np.unique(m[:, side]).astype(int):
                    s, r = m[:, side] == u, rows[u]
                    m[s, 4:6] += sign * shift(tr, rig[r["cam"]], r["t"], r["paint"], m[s, 2:4])
        terms, fit = solve(rows, m, tr, rig, cams)
        for r, v in zip(rows, terms):
            r["paint"] = v.round(7).tolist()
    cm = lambda v, q: round(float(np.percentile(v, q) * 100), 2)
    return dict(
        matches=len(m), before_cm=[cm(fit["before"], q) for q in (50, 90)], after_cm=[cm(fit["after"], q) for q in (50, 90)],
        photographs=len(np.unique(m[:, :2])), camera={c: v.round(5).tolist() for c, v in zip(cams, fit["camera"])},
        start=fit["start"], knot=KNOT, car=fit["car"].round(6).tolist(),
    )
