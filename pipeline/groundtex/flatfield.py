"""Per-camera image-space gain fields solved from ground that was seen more than once.

At night the road is lit by the car's own lamps, and every lens has its own vignetting, exposure and white
balance. All of these stay fixed in a camera's image, while paint, asphalt and street lighting stay fixed in
the world. Comparing two looks at the same ground cell cancels the world term, so lane paint that sits at a
constant offset from the car is not mistaken for lamp pattern. Whatever the overlaps cannot observe is held
at unit gain by the ridge and smoothness terms.
"""

import numpy as np
from scipy.sparse import csr_matrix, diags

NU, NV = 13, 10
NODES = NU * NV
MIN_PAIRED = 500
CLIP = 1.0


def weights(uv01):
    """Bilinear node indices and weights for image positions in [0, 1]^2."""
    x = np.clip(uv01[:, 0], 0, 1) * (NU - 1)
    y = np.clip(uv01[:, 1], 0, 1) * (NV - 1)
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


def solve(cell, cam, uv01, logrgb, ncam, smooth=0.03, ridge=0.0003, anchor=1.0, iters=6, huber=0.10):
    """Fit fields g so that logrgb + g[cam](uv01) agrees between all samples of a ground cell.

    cell: ground cell label per sample, cam: camera index (0 is the colour reference), logrgb: (n, 3).
    Luminance and chroma are solved apart. A colour cast that varies across the road can be booked to either
    camera of a pair, so the reference camera's chroma field is held near flat (`anchor`).
    Returns (fields (ncam, NV, NU, 3), stats).
    """
    _, group, count = np.unique(cell, return_inverse=True, return_counts=True)
    paired = count[group] > 1
    cam, uv01, logrgb = cam[paired], uv01[paired], logrgb[paired]
    _, group = np.unique(group[paired], return_inverse=True)
    n = len(cam)
    seen = np.bincount(cam, minlength=ncam)
    fields = np.zeros((ncam, NV, NU, 3))
    stats = dict(paired_samples=seen.tolist(), residual_before=None, residual_after=None, gain_range=None)
    active = seen >= MIN_PAIRED
    if active.sum() == 0:
        return fields, stats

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

    def residual(g, w):
        v = logrgb + A @ g
        total = np.asarray(G.T @ w).ravel()
        mean = (G.T @ (w[:, None] * v)) / total[:, None]
        return v - mean[group]

    w = np.ones(n)
    g = np.zeros((ncam * NODES, 3))
    stats["residual_before"] = float(np.median(np.abs(residual(g, w).mean(1))))
    for _ in range(iters):
        W = diags(w)
        S = (G.T @ W @ A).tocsr()
        inv = diags(1 / np.asarray(G.T @ w).ravel())
        M = (A.T @ W @ A - S.T @ inv @ S).toarray()
        rhs = A.T @ (w[:, None] * logrgb) - S.T @ (inv @ (G.T @ (w[:, None] * logrgb)))
        luma = rhs.mean(1, keepdims=True)
        g = -np.linalg.solve(M + prior, luma) - np.linalg.solve(M + chroma_prior, rhs - luma)
        err = np.abs(residual(g, w).mean(1))
        w = np.minimum(1, huber / np.maximum(err, 1e-9))
    stats["residual_after"] = float(np.median(err))
    fields[:] = np.clip(g, -CLIP, CLIP).reshape(ncam, NV, NU, 3)
    fields[~active] = 0
    stats["gain_range"] = np.exp([fields.min(), fields.max()]).round(3).tolist()
    return fields, stats
