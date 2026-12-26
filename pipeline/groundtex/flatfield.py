"""Per-camera image-space gain fields solved from ground that was seen more than once.

At night the road is lit by the car's own lamps, and every lens has its own vignetting, exposure and white
balance. All of these stay fixed in a camera's image, while paint, asphalt and street lighting stay fixed in
the world. Comparing two looks at the same ground cell cancels the world term, so lane paint that sits at a
constant offset from the car is not mistaken for lamp pattern. Whatever the overlaps cannot observe is held
at unit gain by the ridge and smoothness terms.

The lamps' share of the light is not constant, though: under street lighting the same lamp pattern shows less.
So every photograph also gets its own few smooth brightness terms, held near zero by a ridge.

Overlaps cannot see one thing at all: a smooth pattern fixed in the world. On a straight, lamp falloff to the side
looks exactly like asphalt that is darker in one lane. `restrain` settles that by not adding contrast across the road.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse import csr_matrix, diags, hstack
from scipy.sparse.linalg import LinearOperator, cg

NU = 13
# Rows crowd towards the bottom: the light falls off by half within a tenth of the image next to the bumper.
ROWS = np.array([0, 0.2, 0.35, 0.47, 0.56, 0.63, 0.69, 0.75, 0.80, 0.84, 0.87, 0.90, 0.93, 0.96, 1])
NV = len(ROWS)
NODES = NU * NV
MIN_PAIRED = 500
CLIP = 0.40
TERMS = 5
ALONG, ACROSS, HALF = 4.0, 0.4, 6.0  # metres: road grid of `restrain` and its reach to either side
LANE = 0.9


def weights(uv01):
    """Bilinear node indices and weights for image positions in [0, 1]^2."""
    x = np.clip(uv01[:, 0], 0, 1) * (NU - 1)
    y = np.interp(uv01[:, 1], ROWS, np.arange(NV))
    i = np.minimum(x.astype(int), NU - 2)
    j = np.minimum(y.astype(int), NV - 2)
    a, b = x - i, y - j
    base = j * NU + i
    index = np.stack((base, base + 1, base + NU, base + NU + 1), 1)
    value = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), 1)
    return index, value


def evaluate(field, uv01):
    """Log gain of one camera's (NV, NU, 3) field at (n, 2) image positions."""
    index, value = weights(uv01)
    return (field.reshape(NODES, -1)[index] * value[..., None]).sum(1)


def terms(uv01):
    """Per-photograph brightness terms: level, two slopes, vertical curvature, dark strip by the bumper."""
    x, y = 2 * uv01[:, 0] - 1, 2 * uv01[:, 1] - 1
    return np.stack([np.ones(len(x)), y, x, y * y - 1 / 3, np.maximum(0, y - 0.6) ** 2 * 6], 1)


def roughness():
    """Second differences along both image axes, one row per interior node triple."""
    rows = []
    for j in range(NV):
        for i in range(NU):
            for step, ok in ((1, 0 < i < NU - 1), (NU, 0 < j < NV - 1)):
                if ok:
                    row = np.zeros(NODES)
                    k = j * NU + i
                    row[[k - step, k, k + step]] = 1, -2, 1
                    rows.append(row)
    return np.array(rows)


def solve(cell, photo, cams, uv01, logrgb, ncam, smooth=0.03, ridge=0.0003, anchor=1.0, wander=0.1, iters=6, huber=0.10):
    """Fit fields g and photo terms b so that logrgb + g[cam](uv01) + b[photo] . terms(uv01) agrees in every cell.

    cell: ground cell label and photo: photograph index per sample, cams: camera index per photograph (0 is the
    colour reference), logrgb: (n, 3). The photo terms are brightness only; `wander` holds them near zero.
    Luminance and chroma are solved apart. A colour cast that varies across the road can be booked to either
    camera of a pair, so the reference camera's chroma field is held near flat (`anchor`).
    Returns (fields (ncam, NV, NU, 3), photo terms (photos, TERMS), stats).
    """
    cams = np.asarray(cams)
    _, group, count = np.unique(cell, return_inverse=True, return_counts=True)
    paired = count[group] > 1
    photo, uv01, logrgb = photo[paired], uv01[paired], logrgb[paired]
    cam = cams[photo]
    _, group = np.unique(group[paired], return_inverse=True)
    n = len(cam)
    seen = np.bincount(cam, minlength=ncam)
    fields = np.zeros((ncam, NV, NU, 3))
    levels = np.zeros((len(cams), TERMS))
    stats = dict(paired_samples=seen.tolist(), residual_before=None, residual_after=None, gain_range=None)
    active = seen >= MIN_PAIRED
    if active.sum() == 0:
        return fields, levels, stats

    index, value = weights(uv01)
    value = value * active[cam][:, None]
    rows = np.repeat(np.arange(n), 4)
    A = csr_matrix(
        (value.ravel(), (rows, (cam[:, None] * NODES + index).ravel())),
        shape=(n, ncam * NODES),
    )
    ncell = group.max() + 1
    G = csr_matrix((np.ones(n), (np.arange(n), group)), shape=(n, ncell))

    per_node = n / (active.sum() * NODES)
    D = roughness()
    prior = np.zeros((ncam * NODES, ncam * NODES))
    for c in range(ncam):
        s = slice(c * NODES, (c + 1) * NODES)
        prior[s, s] = per_node * (smooth * D.T @ D + ridge * np.eye(NODES))
    # One constant per channel is unobservable: keep the reference camera's mean exposure unchanged.
    reference = cam == 0 if active[0] else np.ones(n, bool)
    mean_gain = np.asarray(A[reference].sum(0)).ravel() / reference.sum()
    prior += n * np.outer(mean_gain, mean_gain)
    chroma_prior = prior.copy()
    chroma_prior[:NODES, :NODES] += anchor * per_node * np.eye(NODES)

    nfield, nphoto = ncam * NODES, len(cams)
    value = terms(uv01) * active[cam][:, None]
    rows = np.repeat(np.arange(n), TERMS)
    B = csr_matrix(
        (value.ravel(), (rows, (photo[:, None] * TERMS + np.arange(TERMS)).ravel())),
        shape=(n, nphoto * TERMS),
    )
    AB = hstack([A, B]).tocsr()
    hold = wander * n / nphoto
    outer = np.einsum("ni,nj->nij", value, value).reshape(n, -1)
    by_photo = csr_matrix((np.ones(n), (photo, np.arange(n))), shape=(nphoto, n))

    def centred(v, w):
        total = np.asarray(G.T @ w).ravel()
        mean = (G.T @ (w[:, None] * v)) / total[:, None]
        return v - mean[group]

    def brightness(w, M, start):
        """Fields and photo terms together, matrix-free so that long drives fit in memory."""
        inverse = np.linalg.inv(M + prior)
        blocks = np.linalg.inv((by_photo @ (w[:, None] * outer)).reshape(-1, TERMS, TERMS) + hold * np.eye(TERMS))

        def normal(x):
            out = AB.T @ (w * centred((AB @ x)[:, None], w)[:, 0])
            out[:nfield] += prior @ x[:nfield]
            out[nfield:] += hold * x[nfield:]
            return out

        def precondition(x):
            tail = np.einsum("pij,pj->pi", blocks, x[nfield:].reshape(-1, TERMS))
            return np.r_[inverse @ x[:nfield], tail.ravel()]

        size = (AB.shape[1],) * 2
        rhs = -(AB.T @ (w * centred(logrgb.mean(1, keepdims=True), w)[:, 0]))
        return cg(
            LinearOperator(size, normal, dtype=float),
            rhs,
            x0=start,
            maxiter=150,
            M=LinearOperator(size, precondition, dtype=float),
        )[0]

    w = np.ones(n)
    x = np.zeros(AB.shape[1])
    stats["residual_before"] = float(np.median(np.abs(centred(logrgb, w).mean(1))))
    for _ in range(iters):
        W = diags(w)
        S = (G.T @ W @ A).tocsr()
        inv = diags(1 / np.asarray(G.T @ w).ravel())
        M = (A.T @ W @ A - S.T @ inv @ S).toarray()
        rhs = A.T @ (w[:, None] * logrgb) - S.T @ (inv @ (G.T @ (w[:, None] * logrgb)))
        luma = rhs.mean(1, keepdims=True)
        x = brightness(w, M, x)
        g = x[:nfield, None] - np.linalg.solve(M + chroma_prior, rhs - luma)
        err = np.abs(centred(logrgb + A @ g + (B @ x[nfield:])[:, None], w).mean(1))
        w = np.minimum(1, huber / np.maximum(err, 1e-9))
    stats["residual_after"] = float(np.median(err))
    fields[:] = np.clip(g, -CLIP, CLIP).reshape(ncam, NV, NU, 3)
    fields[~active] = 0
    levels[:] = x[nfield:].reshape(-1, TERMS)
    stats["gain_range"] = np.exp([fields.min(), fields.max()]).round(3).tolist()
    stats["photo_level_rms"] = float(np.sqrt(np.mean(levels[:, 0] ** 2)))
    return fields, levels, stats


def restrain(photo, along, side, raw, even, length, reach=6.0):
    """Log gain on a grid along and across the road that keeps the correction from adding contrast across it.

    photo, along, side, raw, even: per sample its photograph, metres along and left of the driven line, and log
    brightness before and after the correction. Both are compared with the driven lane inside each photograph. Where
    they disagree the smaller contrast wins, or none when they differ in sign. The result is smooth over `reach` metres
    along the road and the same for every photograph, so it can add neither bands nor steps between photographs.
    """
    rows, cols = int(np.ceil(length / ALONG)) + 1, round(2 * HALF / ACROSS) + 1
    near = np.abs(side) <= HALF
    photo, raw, even = photo[near], raw[near], even[near]
    row = np.clip(np.rint(along[near] / ALONG).astype(int), 0, rows - 1)
    col = np.rint((side[near] + HALF) / ACROSS).astype(int)
    view = photo * rows + row
    lane = np.abs(side[near]) < LANE
    size = view.max() + 1
    inside = np.bincount(view[lane], minlength=size)
    usable = inside[view] >= 5
    profiles = []
    weight = np.zeros((rows, cols))
    np.add.at(weight, (row[usable], col[usable]), 1)
    blur = lambda a: gaussian_filter1d(a, reach / ALONG, axis=0, mode="nearest")
    for value in (raw, even):
        level = np.bincount(view[lane], value[lane], minlength=size) / np.maximum(inside, 1)
        total = np.zeros((rows, cols))
        np.add.at(total, (row[usable], col[usable]), (value - level[view])[usable])
        profile = blur(total) / np.maximum(blur(weight), 1e-6)
        # Continue the outermost measured column, and drop lane markings, which are narrower than the filter.
        for line, known in zip(profile, blur(weight) > 1):
            line[:] = np.interp(np.arange(cols), np.flatnonzero(known), line[known]) if known.any() else 0
        profiles.append(median_filter(profile, (1, 5), mode="nearest"))
    before, after = profiles
    target = np.median([before, after, np.zeros_like(after)], 0)
    grid = gaussian_filter1d(target - after, 1.0, axis=1, mode="nearest")
    return np.clip(grid - grid[:, cols // 2 - 1 : cols // 2 + 2].mean(1, keepdims=True), -CLIP, CLIP)


def on_road(grid, along, side):
    """Bilinear lookup in a `restrain` grid; positions beyond its edge take the edge value."""
    y = np.clip(along / ALONG, 0, len(grid) - 1.001)
    x = np.clip((side + HALF) / ACROSS, 0, grid.shape[1] - 1.001)
    j, i = y.astype(int), x.astype(int)
    b, a = y - j, x - i
    row = lambda j: grid[j, i] * (1 - a) + grid[j, i + 1] * a
    return row(j) * (1 - b) + row(j + 1) * b
