"""Static photographic ground. Coarse grid is exclusively ownership/evidence; colour is always resampled from native JPEG."""

import argparse, hashlib, json, os, time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from pipeline.common.epipolar import pair_seed
from pipeline.common.render_target import require_render_host
from pipeline.common.rig import Trajectory, load_rig, frame_table
from pipeline.photo.model import Photometry, basis
from pipeline.road.geometry import ground_to_pixels
from pipeline.road.scene import reader
from pipeline.groundtex import chroma
from pipeline.groundtex import flatfield
from pipeline.groundtex import lane_consensus
from pipeline.groundtex.night import flatfield_enabled

C = 0.04
N = 256
M = C * N
G = 8
W = Path(os.getenv("GT_WORK", "work/groundtex"))
OUT = Path(os.getenv("GT_OUT", "scene/stitched-opt-v4/ground"))
ROAD = Path("scene/road-stitched-v2")
if os.getenv("GT_FLATFIELD") not in ("0", "1"):
    os.environ["GT_FLATFIELD"] = "1" if flatfield_enabled() else "0"
FLAT = os.getenv("GT_FLATFIELD") == "1"
FLAT_PITCH = 0.20
from pipeline.common.cams import CAMS
from pipeline.common.holdout import held
cv.setNumThreads(1)


def dump(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, separators=(",", ":"), allow_nan=False))
    tmp.replace(p)


def read(p):
    return json.loads(Path(p).read_text())


@lru_cache(1)
def inputs():
    tr = Trajectory()
    rig = load_rig()
    ph = Photometry("stitched-ground-v2")
    return tr, rig, ph


@lru_cache(6)
def table(cam):
    return frame_table(cam)


@lru_cache(32)
def files(cam, kind):
    path = (
        Path("maps/movers-v1/remove") if kind == "remove" else Path("masks") / kind
    ) / cam
    return set(int(p.stem) for p in path.glob("*.png"))


def schedule(t0, t1):
    tr, rig, _ = inputs()
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tr.p[:, :2], axis=0), axis=1))]
    ex = read("work/stitch-v2/exposures.json")
    rows = []
    for cam in CAMS:
        hold = {e["n"] for e in ex[cam] if e["hold"]}
        road = files(cam, "road")
        mov = files(cam, "remove")
        ds = 1.5 if cam == "front" else (2.5 if cam == "back" else 2.0)
        pool = {}
        for e in table(cam):
            n, t = e["n"], e["t"]
            if not t0 <= t <= t1 or n in hold or n % 29 == 7 or held(t):
                continue
            s = np.interp(t, tr.t, arc)
            k = int(s / ds)
            qual = (
                (n in road) * 3
                + (n in mov) * 0.45
                - abs(s / ds - k - 0.5)
                - 0.01 * abs(e.get("ax", 0))
            )
            if k not in pool or qual > pool[k][0]:
                pool[k] = (qual, dict(cam=cam, n=n, t=t, arc=round(s, 4)))
        rows.extend(v[1] for v in pool.values())
    # Integrate along the drive so each camera meets its own recent paint, not a
    # canvas already filled by every front frame of the clip.
    rows.sort(key=lambda r: (r["arc"], CAMS.index(r["cam"])))
    return rows


def slices(box):
    x, y, w, h = box
    for j in range(y // N, (y + h - 1) // N + 1):
        for i in range(x // N, (x + w - 1) // N + 1):
            X, Y = max(x, i * N), max(y, j * N)
            u, v = min(x + w, (i + 1) * N), min(y + h, (j + 1) * N)
            yield (
                (i, j),
                np.s_[Y - j * N : v - j * N, X - i * N : u - i * N],
                np.s_[Y - y : v - y, X - x : u - x],
            )


D = np.dtype([("rgb", "u1", 3), ("q", "f2"), ("id", "i4"), ("ok", "u1")])


class Canvas:
    def __init__(self):
        self.tiles = {}
        self.dirty = set()

    def get(self, box):
        a = np.zeros((box[3], box[2]), D)
        for k, s, b in slices(box):
            if k in self.tiles:
                a[b] = self.tiles[k][s]
        return a

    def put(self, box, a):
        for k, s, b in slices(box):
            if not a[b]["id"].any():
                continue
            if k not in self.tiles:
                self.tiles[k] = np.zeros((N, N), D)
            if not np.array_equal(self.tiles[k][s], a[b]):
                self.tiles[k][s] = a[b]
                self.dirty.add(k)


class RgbCanvas:
    """Uncorrected strip colours used only for overlap registration."""

    def __init__(self):
        self.tiles = {}

    def get(self, box):
        a = np.zeros((box[3], box[2], 3), np.uint8)
        for k, s, b in slices(box):
            if k in self.tiles:
                a[b] = self.tiles[k][s]
        return a

    def put(self, box, rgb, ids):
        for k, s, b in slices(box):
            if not ids[b].any():
                continue
            if k not in self.tiles:
                self.tiles[k] = np.zeros((N, N, 3), np.uint8)
            self.tiles[k][s] = rgb[b]


REG = RgbCanvas()


@lru_cache(1)
def height_model():
    tr = inputs()[0]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tr.p[:, :2], axis=0), axis=1))]
    ts = np.interp(np.arange(0, arc[-1], 0.55), arc, tr.t)
    T = tr.T_world_ego(ts)
    n, h = tr.ground_plane(ts)
    norm = np.einsum("nij,nj->ni", T[:, :3, :3], n)
    p = T[:, :3, 3] - norm * h[:, None]
    return cKDTree(p[:, :2]), p, norm


def height(xy):
    tree, p, n = height_model()
    d, k = tree.query(xy, k=6)
    z = p[k, 2] - np.sum((xy[..., None, :] - p[k, :2]) * n[k, :2], axis=-1) / n[k, 2]
    wt = 1 / (0.15 + d * d)
    return (z * wt).sum(-1) / wt.sum(-1)


@lru_cache(1)
def roadtiles():
    return read(ROAD / "map.json")["tiles"]


@lru_cache(100)
def support(k):
    # Geometry prior only. Use small, near-horizontal discs validated by the ground builder;
    # reject coarse distant guesses. Never fetch their RGB into the atlas.
    i, j = k
    x = i * M
    y = j * M
    pad = 5
    h = np.zeros((N + 2 * pad, N + 2 * pad), "B")
    for e in roadtiles():
        a, b, _, A, B, _ = e["bbox"]
        if a > x + M + 0.2 or b > y + M + 0.2 or A < x - 0.2 or B < y - 0.2:
            continue
        q = reader(ROAD / e["file"])
        sel = (
            (abs(q[:, 0] - x - M / 2) < M / 2 + 0.20)
            & (abs(q[:, 1] - y - M / 2) < M / 2 + 0.20)
            & (q[:, 5] > 0.91)
            & (q[:, 10] < np.log(0.17))
            & (q[:, 11] < np.log(0.20))
        )
        xy = q[sel, :2]
        ix = np.floor((xy - [x, y]) / C).astype(int) + pad
        ix = ix.clip(0, len(h) - 1)
        h[ix[:, 1], ix[:, 0]] = 255
    h = cv.dilate(h, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    return h[pad:-pad, pad:-pad]


def footprint(r):
    tr, rig, _ = inputs()
    cam = rig[r["cam"]]
    T = tr.T_world_ego(r["t"]) @ cam.T_ego_cam
    xy = T[:2, 3]
    f = T[:2, 2]
    f = f / np.linalg.norm(f)
    s = np.array([-f[1], f[0]])
    ra = 18.0 if cam.name == "front" else (9.5 if cam.name == "back" else 16.0)
    half = 0.45 if cam.name == "front" else (1.8 if cam.name == "back" else 1.15)
    pts = np.array(
        [
            xy + s * b + a * f
            for a, b in [
                (0, -2),
                (0, 2),
                (ra, -min(ra * half, 13)),
                (ra, min(ra * half, 13)),
            ]
        ]
    )
    lo = np.floor(pts.min(0) / (0.16)).astype(int) * 4 - 4
    hi = np.ceil(pts.max(0) / 0.16).astype(int) * 4 + 4
    return tuple(map(int, [*lo, *(hi - lo)])), xy, ra


@lru_cache(48)
def field(path):
    f = np.load(path)
    return f["xy"].copy(), f["d"].astype("f"), f["gain"].astype("f")


def localfield(r, xy, kind):
    origin, delta, gain = field(r["field"])
    return cv.remap(
        delta if kind == "d" else gain,
        ((xy - origin) / 0.32).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )


@lru_cache(2)
def worldfield(path):
    with np.load(path) as f:
        return f["origin"], f["delta"].astype("f"), float(f["pitch"])


def corrected_xy(r, xy):
    if "worldfit" in r:
        origin, delta, pitch = worldfield(r["worldfit"])
        xy = xy + cv.remap(
            delta, ((xy - origin) / pitch).astype("f"), None, cv.INTER_LINEAR
        )
    for region in r.get("patch_shifts", []):
        centre, axis, half, delta = map(np.asarray, region)
        d = np.max(abs((xy - centre) @ axis) / half, axis=-1)
        v = np.clip((1.4 - d) / 0.35, 0, 1)
        xy = xy + delta * (v * v * (3 - 2 * v))[..., None]
    if "field" in r:
        xy = xy + localfield(r, xy, "d")
    A = np.array(r.get("A", [[1, 0, 0], [0, 1, 0]]))
    pivot = np.array(r.get("pivot", [0, 0]))
    return (xy - pivot) @ A[:, :2].T + pivot + A[:, 2]


def uvgrid(r, origin, size, cell, step):
    # The outer projection lattice sits on actual texel centres (including a halo),
    # so interpolation does not clamp near block boundaries.
    tr, rig, ph = inputs()
    cam = rig[r["cam"]]
    w, h = size
    xx = np.arange(-step, w + step, step)
    yy = np.arange(-step, h + step, step)
    x, y = np.meshgrid(xx, yy)
    xy = origin + (np.stack((x, y), -1) + 0.5) * cell
    xy = corrected_xy(r, xy)
    uv, _, _ = ground_to_pixels(cam, tr, r["t"], xy, 40)
    uu = uv.astype("f")
    xx, yy = np.meshgrid(
        np.arange(w, dtype="f") / step + 1, np.arange(h, dtype="f") / step + 1
    )
    uv = cv.remap(uu, xx, yy, cv.INTER_LINEAR)
    return uv


def sam(im, uv, cam, near=False):
    uv = uv * np.array([im.shape[1] / cam.width, im.shape[0] / cam.height], "f") - 0.5
    return cv.remap(
        im,
        uv,
        None,
        cv.INTER_NEAREST if near else cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
    )


@lru_cache(20)
def image(c, n, half):
    return cv.imread(
        f"data/drive/frames/{c}/{n:06d}.jpg",
        cv.IMREAD_REDUCED_COLOR_2 if half else cv.IMREAD_COLOR,
    )


@lru_cache(1)
def flatfields():
    path = W / "flatfield.npz"
    if not (FLAT and path.exists()):
        return None
    with np.load(path) as f:
        names = f["names"].tolist()
        photos = zip(f["cams"], f["frames"], f["levels"])
        return dict(zip(names, f["fields"])), {(names[c], int(n)): v for c, n, v in photos}


@lru_cache(1)
def driven_line():
    """Tree over the driven line, its points, metres along it and its unit direction."""
    tr = inputs()[0]
    xy = tr.T_world_ego(np.arange(tr.t[0], tr.t[-1], 0.02))[:, :2, 3]
    keep = [0]
    for k, p in enumerate(xy):
        if np.linalg.norm(p - xy[keep[-1]]) > 0.1:
            keep.append(k)
    xy = xy[keep]
    if len(xy) < 2:
        return None
    ahead = np.gradient(xy, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    return cKDTree(xy), xy, np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))], ahead


def road_position(xy):
    """Metres along the driven line and metres to its left."""
    tree, line, metres, ahead = driven_line()
    k = tree.query(xy)[1]
    away = xy - line[k]
    return metres[k] + (away * ahead[k]).sum(-1), ahead[k, 0] * away[..., 1] - ahead[k, 1] * away[..., 0]


@lru_cache(1)
def roadgain_grid():
    path = W / "flatfield.npz"
    if not (FLAT and path.exists()):
        return None
    with np.load(path) as f:
        return f["road"]


def roadgain(origin, size, cell):
    """Gain of the contrast limit over an export tile. It is smooth, so sample it coarsely."""
    n = 33
    at = (np.arange(n) + 0.5) * size / n
    xx, yy = np.meshgrid(origin[0] + at * cell, origin[1] + at * cell)
    log = flatfield.on_road(roadgain_grid(), *road_position(np.stack((xx, yy), -1)))
    return cv.resize(np.exp(log).astype("f"), (size, size), interpolation=cv.INTER_LINEAR)


def flatgain(c, n, uv):
    """Log gain of the fitted light correction at image positions in [0, 1]^2, or None when it is off."""
    flat = flatfields()
    if flat is None:
        return None
    fields, levels = flat
    log = flatfield.evaluate(fields[c], uv)
    if (c, n) in levels:
        log = log + (flatfield.terms(uv) @ levels[c, n])[:, None]
    return log


@lru_cache(48)
def gainmap(c, n, lighting=False):
    ph = inputs()[2]
    i, g, v = ph.params(c, n)
    x, y = np.meshgrid((np.arange(65) + 0.5) / 65, (np.arange(49) + 0.5) / 49)
    uv = np.stack([x, y], -1).reshape(-1, 2)
    log = np.clip(g + basis(uv) @ v, -0.65, 0.65)
    # Flat-field is a lighting correction. Applying it before registration warps
    # the photometry that LK and phase correlation use to lock lane paint.
    if lighting:
        flat = flatgain(c, n, uv)
        if flat is not None:
            log = log + flat
    return np.exp(log).reshape(49, 65, 3)[:, :, ::-1].astype("f")


def photo(r, uv, half, source=None, lighting=False):
    c = r["cam"]
    n = r["n"]
    cam = inputs()[1][c]
    raw = sam(image(c, n, half) if source is None else source, uv, cam)
    gain = sam(
        gainmap(c, n, lighting),
        uv.clip(
            [cam.width / 130, cam.height / 98],
            [cam.width * (1 - 1 / 130), cam.height * (1 - 1 / 98)],
        ).astype("f"),
        cam,
    )
    return np.uint8(
        np.clip(raw * gain * np.array(r.get("gain", [1, 1, 1])) + 0.5, 0, 255)
    )


def coarse(r):
    box, pos, ra = footprint(r)
    x, y, w, h = box
    c = r["cam"]
    cam = inputs()[1][c]
    origin = np.array([x, y]) * C
    uv = uvgrid(r, origin, (w, h), C, 4)
    # Seam cuts and strip gains are chosen on the canvas. Export later resamples
    # with the night flat field, so the canvas has to use that same correction.
    bgr = photo(r, uv, True, lighting=FLAT)
    # Keep an uncorrected copy for LK/phase: flattening lamp falloff before
    # registration moved held-out front paint in the previous night pass.
    bgr_reg = photo(r, uv, True, lighting=False) if FLAT else bgr
    valid = cam.mask_at(uv)
    n = r["n"]
    sem = np.zeros((h, w), "B")
    for kind in ["road", "sky", "dyn", "remove"]:
        if n not in files(c, kind):
            continue
        root = (
            Path("maps/movers-v1/remove") if kind == "remove" else Path("masks") / kind
        )
        raw = cv.imread(str(root / c / f"{n:06d}.png"), -1)
        m = sam(np.uint8(raw > 0), uv, cam, True)
        if kind == "road":
            sem = m
        else:
            valid &= cv.dilate(m, np.ones((5, 5), "B")) == 0
    xx, yy = np.meshgrid(
        (np.arange(w) + 0.5) * C + origin[0], (np.arange(h) + 0.5) * C + origin[1]
    )
    d = np.hypot(xx - pos[0], yy - pos[1])
    valid &= (d < ra) & (d > 1.5)
    prior = np.zeros((h, w), "B")
    for k, s, b in slices(box):
        prior[b] = support(k)[s]
    valid &= (prior > 0) | (sem > 0)
    edge = cv.distanceTransform(valid.astype("B"), cv.DIST_L2, 3)
    valid &= edge > 2
    # Smallest singular value measures pixels per ground metre in the worst direction.
    dx = np.gradient(uv, axis=1) / C
    dy = np.gradient(uv, axis=0) / C
    a = (dx**2).sum(2)
    b = (dy**2).sum(2)
    off = (dx * dy).sum(2)
    smin = np.sqrt(np.maximum(0, (a + b - np.hypot(a - b, 2 * off)) * 0.5))
    grey = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    hf = abs(grey.astype("f") - cv.GaussianBlur(grey, (5, 5), 1.1))
    sharp = np.percentile(hf[valid], 85) if valid.any() else 0
    # Native FOV, foreshortening, actual detail, masks, and distance from invalid pixels.
    q = (
        (4.8 if c == "front" else 1.0)
        * np.clip((smin / 95) ** 0.55, 0.14, 1.9)
        * np.clip(edge / 18, 0.3, 1)
        * (0.88 + 0.12 * sem)
        * np.clip(0.93 + 0.025 * sharp, 0.93, 1.12)
    )
    # Headlight cores and specular blowouts make poor atlas texels and float as
    # bright islands; keep them only when no cleaner look of the same cell exists.
    glare = np.clip((grey.astype("f") - 214.0) / 32.0, 0, 1)
    if valid.any():
        road = float(np.median(grey[valid]))
        if road < 90:
            # Night glare is often well below the daytime blowout gate, but still
            # far brighter than the surrounding asphalt.
            glare = np.maximum(
                glare, np.clip((grey.astype("f") - (road + 48.0)) / 36.0, 0, 1)
            )
            glare = np.where(
                cv.morphologyEx(grey, cv.MORPH_GRADIENT, np.ones((3, 3), "B")) < 16,
                glare,
                0,
            )
    q = q * (1.0 - 0.84 * glare)
    # Unlit pixels, such as the strip behind the bumper's shadow, only hold amplified noise: prefer a lit look.
    dark = flatgain(c, n, (uv.reshape(-1, 2) / [cam.width, cam.height]).clip(0, 1)) if FLAT else None
    if dark is not None:
        q = q * np.exp(-np.maximum(dark.mean(1), 0)).reshape(q.shape)
    q = np.where(valid, q, 0).astype("f")
    return box, bgr, q, sem, bgr_reg


def flat_samples(r):
    """Ground cells this observation sees on the road, with image position and log RGB."""
    tr, rig, _ = inputs()
    c, n = r["cam"], r["n"]
    cam = rig[c]
    if n not in files(c, "road"):
        return None
    (x, y, w, h), pos, ra = footprint(r)
    lo = np.floor(np.array([x, y]) * C / FLAT_PITCH).astype(int)
    hi = np.ceil(np.array([x + w, y + h]) * C / FLAT_PITCH).astype(int)
    ix, iy = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
    xy = (np.stack((ix, iy), -1) + 0.5) * FLAT_PITCH
    uv = ground_to_pixels(cam, tr, r["t"], xy, 40)[0].astype("f")
    d = np.linalg.norm(xy - pos, axis=-1)
    valid = cam.mask_at(uv) & (d < ra) & (d > 1.5)
    for kind in ["road", "sky", "dyn", "remove"]:
        if n not in files(c, kind):
            continue
        root = (
            Path("maps/movers-v1/remove") if kind == "remove" else Path("masks") / kind
        )
        m = sam(np.uint8(cv.imread(str(root / c / f"{n:06d}.png"), -1) > 0), uv, cam, True)
        valid &= (m > 0) if kind == "road" else (m == 0)
    if not valid.any():
        return None
    im = cv.GaussianBlur(image(c, n, True), (0, 0), 1.5)
    bgr = photo(r, uv, True, im).astype("f")[valid]
    rgb = bgr[:, ::-1]
    keep = (rgb.max(1) < 250) & (rgb.max(1) > 3)
    cell = (ix[valid].astype("i8") << 32) + iy[valid]
    return cell[keep], (uv[valid] / [cam.width, cam.height])[keep], np.log(rgb[keep] + 4)


def fit_flatfields(workers):
    tr = inputs()[0]
    rows = schedule(tr.t[0], tr.t[-1])
    with ThreadPoolExecutor(workers) as ex:
        found = [(r, s) for r, s in zip(rows, ex.map(flat_samples, rows)) if s]
    if not found:
        raise ValueError("flat field needs road masks on the scheduled frames")
    cell, uv, value = (np.concatenate([s[k] for _, s in found]) for k in range(3))
    photo = np.concatenate([np.full(len(s[0]), k) for k, (_, s) in enumerate(found)])
    cams = [CAMS.index(r["cam"]) for r, _ in found]
    fields, levels, stats = flatfield.solve(cell, photo, cams, uv, value, len(CAMS))
    raw, even = value.mean(1), value.mean(1) + (flatfield.terms(uv) * levels[photo]).sum(1)
    for c in range(len(CAMS)):
        mine = np.array(cams)[photo] == c
        even[mine] += flatfield.evaluate(fields[c], uv[mine]).mean(1)
    road = np.zeros((2, round(2 * flatfield.HALF / flatfield.ACROSS) + 1))
    if driven_line():
        iy = cell.astype("i4").astype("i8")
        xy = (np.stack(((cell - iy) >> 32, iy), 1) + 0.5) * FLAT_PITCH
        road = flatfield.restrain(photo, *road_position(xy), raw, even, driven_line()[2][-1])
    tmp = W / "flatfield.tmp.npz"
    np.savez(tmp, names=np.array(CAMS), fields=fields, cams=cams, frames=[r["n"] for r, _ in found], levels=levels, road=road)
    tmp.replace(W / "flatfield.npz")
    dump(W / "flatfield.json", stats)
    flatfields.cache_clear()
    roadgain_grid.cache_clear()
    gainmap.cache_clear()
    print("flatfield", json.dumps(stats), flush=True)


def night_gray(im, mask):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    sel = mask > 0
    if sel.any() and float(np.median(g[sel])) < 78:
        return cv.createCLAHE(2.2, (8, 8)).apply(g), True
    return g, False


def phase_align(a, b, mask, min_resp=0.16):
    """Translation of b relative to a on the overlap, in pixels."""
    sel = mask > 0
    if sel.sum() < 200:
        return None
    aa = a.astype("f")
    bb = b.astype("f")
    aa = np.where(sel, aa, float(aa[sel].mean()))
    bb = np.where(sel, bb, float(bb[sel].mean()))
    win = cv.createHanningWindow((aa.shape[1], aa.shape[0]), cv.CV_32F)
    (dx, dy), resp = cv.phaseCorrelate(aa, bb, win)
    if not np.isfinite([dx, dy, resp]).all() or resp < min_resp:
        return None
    if np.hypot(dx, dy) > 10:
        return None
    return float(dx), float(dy), float(resp)


def glare_mask(im):
    """Smooth headlight cores. Lane paint is bright too, but it has a strong edge."""
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    grad = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((3, 3), "B"))
    return (gray > 158) & (grad < 14)


def gradient_image(gray):
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3)
    mag = cv.magnitude(gx, gy)
    peak = float(np.percentile(mag, 99)) if mag.size else 1.0
    return np.uint8(np.clip(mag * (255.0 / max(peak, 1.0)), 0, 255))


PREV = {}
LANE_LOCK_CM = 1.0


def lane_lock_enabled():
    """Lane lock stays off unless GT_LANE_LOCK=1. Main has no lock."""
    return os.getenv("GT_LANE_LOCK") == "1"


# Each skip stays off unless the matching variable is 1. Unset keeps the
# export bytes that 760fa704 wrote.
SKIP_DILATE = "TRV_SKIP_DILATE_OPAQUE"
SKIP_EXPOSURE = "TRV_SKIP_REPEATER_EXPOSURE"
SKIP_NEUTRALIZE = "TRV_SKIP_NEUTRALIZE_ASPHALT"


def skip_export_pass(name):
    return os.getenv(name) == "1"


def finish_export_colour(bgr, alpha, labels, obs):
    """Apply the three export passes unless that pass is skipped.

    Neutralize runs before repeater exposure so the red-cast mask sees the
    colours exposure has not yet scaled.
    """
    out = bgr
    if not skip_export_pass(SKIP_DILATE):
        out = dilate_opaque_color(out, alpha)
    if not skip_export_pass(SKIP_NEUTRALIZE):
        covered = np.asarray(alpha) > 0
        out = chroma.neutralize_asphalt(out, covered)
    if not skip_export_pass(SKIP_EXPOSURE):
        out = match_repeater_exposure(out, labels, obs)
    return out


def lane_lock_summary(obs):
    """Applied count and each rejection reason, for the Mac run log."""
    reasons = {}
    applied = 0
    recorded = 0
    for row in obs:
        lock = (row.get("registration") or {}).get("lane_lock")
        if not lock:
            continue
        recorded += 1
        if lock.get("applied"):
            applied += 1
            reasons["applied"] = reasons.get("applied", 0) + 1
        else:
            reason = lock.get("reason") or "rejected"
            reasons[reason] = reasons.get(reason, 0) + 1
    return dict(strips=len(obs), recorded=recorded, applied=applied, reasons=reasons)


def _lane_lock(old, rgb, valid, A, stats, row, box):
    """Nudge a strip onto the canvas lane ridges when the residual is still large."""
    if valid is None or int(np.asarray(valid).sum()) < 80:
        stats = dict(stats)
        stats["lane_lock"] = dict(applied=False, reason="overlap too small")
        return A, stats
    h, w = valid.shape
    warped = cv.warpAffine(rgb, A, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    before = lane_consensus.residual_cm(old, warped, valid)
    if before is None or before < LANE_LOCK_CM:
        stats = dict(stats)
        stats["lane_lock"] = dict(
            applied=False,
            reason="residual below gate" if before is not None else "no residual",
            before_cm=None if before is None else round(before, 3),
        )
        return A, stats
    tr = inputs()[0]
    heading = tr.T_world_ego(row["t"])[:2, 0]
    along, left = lane_consensus.road_axes_from_heading(heading)
    origin = np.array(box[:2], float) * C
    dx, dy, lock = lane_consensus.overlap_shift(
        old, warped, valid, origin, C, along, left
    )
    if not lock.get("applied"):
        stats = dict(stats)
        stats["lane_lock"] = lock
        return A, stats
    # overlap_shift returns the canvas shift of the new strip. Registration A is
    # an inverse map, so the translation added to A has the opposite sign.
    candidate = lane_consensus.compose_translation(A, -dx, -dy)
    trial = cv.warpAffine(
        rgb, candidate, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    after = lane_consensus.residual_cm(old, trial, valid)
    stats = dict(stats)
    stats["lane_lock"] = dict(lock, before_cm=round(before, 3), after_cm=None if after is None else round(after, 3))
    if after is None or after > before - 0.25:
        stats["lane_lock"]["applied"] = False
        stats["lane_lock"]["reason"] = "residual did not improve"
        return A, stats
    return candidate, stats



def place_overlap(box_a, rgb_a, q_a, box_b, rgb_b, q_b):
    x0, y0, w0, h0 = box_a
    x1, y1, w1, h1 = box_b
    x, y = min(x0, x1), min(y0, y1)
    width = max(x0 + w0, x1 + w1) - x
    height = max(y0 + h0, y1 + h1) - y
    old = np.zeros((height, width, 3), np.uint8)
    rgb = np.zeros_like(old)
    oq = np.zeros((height, width), np.float32)
    q = np.zeros((height, width), np.float32)
    old[y0 - y : y0 - y + h0, x0 - x : x0 - x + w0] = rgb_a
    oq[y0 - y : y0 - y + h0, x0 - x : x0 - x + w0] = q_a
    rgb[y1 - y : y1 - y + h1, x1 - x : x1 - x + w1] = rgb_b
    q[y1 - y : y1 - y + h1, x1 - x : x1 - x + w1] = q_b
    return old, rgb, (oq > 0) & (q > 0), (x1 - x, y1 - y)


def registration(old, rgb, valid, cam="front"):
    # Track nominal-ground corners between the two ortho strips, with a backward check.
    h, w = valid.shape
    mask = cv.erode(valid.astype("B"), np.ones((11, 11), "B")) * 255
    # Headlight pools move with the lamps, not the road. Drop them before LK/phase.
    mask[glare_mask(old) | glare_mask(rgb)] = 0
    null = np.eye(2, 3, dtype="f")
    if (mask > 0).sum() < 160:
        return null, dict(matches=0)
    a, night_a = night_gray(old, mask)
    b, night_b = night_gray(rgb, mask)
    night = night_a or night_b
    if cam != "front" and (mask > 0).any():
        sel = mask > 0
        matched = b.astype("f")
        matched[sel] = (matched[sel] - matched[sel].mean()) * (
            (a[sel].std() + 1e-3) / (b[sel].std() + 1e-3)
        ) + a[sel].mean()
        b = np.clip(matched, 0, 255).astype("u1")
    p = cv.goodFeaturesToTrack(
        a,
        280 if night else 190,
        0.008 if night else 0.012,
        6 if night else 8,
        mask=mask,
        blockSize=5,
    )
    stats = dict(matches=0)
    A = None
    if p is not None and len(p) >= 5:
        kw = dict(
            winSize=(25, 25) if night else (19, 19),
            maxLevel=3 if night else 2,
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 22, 0.03),
        )
        q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, **kw)
        rev, ok2, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, **kw)
        sel = (
            (ok[:, 0] > 0)
            & (ok2[:, 0] > 0)
            & (np.linalg.norm(rev - p, axis=2)[:, 0] < (1.15 if night else 0.85))
            & (np.linalg.norm(q - p, axis=2)[:, 0] < (12 if night else 11))
        )
        p = p[sel, 0]
        q = q[sel, 0]
        stats = dict(matches=len(p))
        if len(p) >= 5:
            cv.setRNGSeed(pair_seed(cam, p.tobytes(), q.tobytes()))
            A, m = cv.estimateAffinePartial2D(
                p, q, method=cv.RANSAC, ransacReprojThreshold=1.20, maxIters=300
            )
            if A is not None:
                inl = m[:, 0] > 0
                pivot = np.array([w / 2, h / 2])
                shift = A[:, :2] @ pivot + A[:, 2] - pivot
                if inl.sum() < 5 or inl.mean() < 0.32:
                    A = None
                else:
                    if (
                        np.linalg.norm(A[:, :2] - np.eye(2)) > 0.032
                        or np.ptp(p[inl], axis=0).min() < 12
                    ):
                        delta = np.median(q[inl] - p[inl], axis=0)
                        A = null.copy()
                        A[:, 2] = delta
                        shift = delta
                    if np.linalg.norm(shift) > 10:
                        A = None
                    else:
                        residual = np.linalg.norm(
                            p[inl] @ A[:, :2].T + A[:, 2] - q[inl], axis=1
                        )
                        stats.update(
                            inliers=int(inl.sum()),
                            before_cm=round(
                                float(
                                    np.median(np.linalg.norm(p[inl] - q[inl], axis=1))
                                    * 4
                                ),
                                3,
                            ),
                            after_cm=round(float(np.median(residual) * 4), 3),
                        )
                        if stats["after_cm"] <= 8 or cam == "front":
                            return A.astype("f"), stats
                        A = None
    # Front paint is already locked by LK on most night frames. A phase shift of a
    # couple of centimetres on those frames moved held-out markings, so keep phase
    # for the side and rear cameras whose LK tracks fail on glare and smear.
    if cam == "front":
        return null, stats
    phase = phase_align(a, b, mask)
    if phase is None or phase[2] < 0.28:
        # Cross-camera overlap often disagrees in brightness but still shares edges.
        phase = phase_align(gradient_image(a), gradient_image(b), mask, min_resp=0.20)
        if phase is None or phase[2] < 0.22:
            return null, stats
    dx, dy, resp = phase
    A = null.copy()
    A[:, 2] = (dx, dy)
    stats.update(
        matches=max(stats.get("matches", 0), 5),
        inliers=5,
        before_cm=round(float(np.hypot(dx, dy) * 4), 3),
        after_cm=0.0,
        phase=round(resp, 3),
    )
    return A.astype("f"), stats


def seam(rgb, old, q, oq):
    # Binary s/t cut at 8 cm. Unary cost is relative resolution. Pairwise cut cost is
    # high over paint, kerbs and unmatched edges; near-identical asphalt is inexpensive.
    f = 2
    H, W = q.shape
    sm = lambda x: cv.resize(x, (W // f, H // f), interpolation=cv.INTER_AREA)
    qn, qo = sm(q), sm(oq)
    new = qn > qo
    overlap = (qn > 0) & (qo > 0)
    if not overlap.any():
        return q > oq
    ratio = (qn + 0.0001) / (qo + 0.0001)
    band = overlap & (ratio > 0.40) & (ratio < 2.55)
    idx = np.full(new.shape, -1, "i")
    yy, xx = np.nonzero(band)
    n = len(xx)
    if n:
        idx[yy, xx] = np.arange(n)
        a = sm(rgb).astype("f")
        b = sm(old).astype("f")
        gray = lambda im: cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        g = np.maximum(
            cv.morphologyEx(gray(a), cv.MORPH_GRADIENT, np.ones((3, 3), "B")),
            cv.morphologyEx(gray(b), cv.MORPH_GRADIENT, np.ones((3, 3), "B")),
        )
        diff = np.mean(abs(a - b), 2)
        paint = np.maximum(gray(a), gray(b)) > 118
        paint = cv.dilate(paint.astype("B"), np.ones((3, 3), "B")) > 0
        penalty = 25 + 2.2 * g + 4.5 * diff + 42 * paint
        ids = np.arange(n)
        unary = 55 * np.log(ratio[yy, xx])
        src = np.maximum(0, unary)
        sink = np.maximum(0, -unary)
        ii = []
        jj = []
        vv = []
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            Y = np.clip(yy + dy, 0, new.shape[0] - 1)
            X = np.clip(xx + dx, 0, new.shape[1] - 1)
            other = idx[Y, X]
            weight = (penalty[yy, xx] + penalty[Y, X]) * 0.5
            free = other >= 0
            ii.append(ids[free])
            jj.append(other[free])
            vv.append(weight[free])
            src += weight * (~free & new[Y, X])
            sink += weight * (~free & ~new[Y, X] & (qo[Y, X] > 0))
        ii.extend([np.full(n, n), ids])
        jj.extend([ids, np.full(n, n + 1)])
        vv.extend([src, sink])
        mat = coo_matrix(
            (np.concatenate(vv).astype("i"), (np.concatenate(ii), np.concatenate(jj))),
            shape=(n + 2, n + 2),
        ).tocsr()
        flow = maximum_flow(mat, n, n + 1).flow
        res = mat - flow
        res.eliminate_zeros()
        reach = breadth_first_order(res, n, return_predecessors=False)
        keep = np.zeros(n, bool)
        keep[reach[reach < n]] = 1
        new[yy, xx] = keep
    return (
        (cv.resize(new.astype("B"), (W, H), interpolation=cv.INTER_NEAREST) > 0)
        | (oq == 0)
    ) & (q > 0)


FALLBACK_MAX_PX = 6.0  # 24 cm on the 4 cm canvas. 30–39 cm shifts sit near the 40 cm LK cap.


def accept_fallback(A, stats, box_wh, front_rgb=None, warped_rgb=None, front_mask=None):
    """Keep a same-camera fallback only when the shift stays well below the LK cap.

    Night side and rear overlaps also contain headlights and glare, so a centroid
    of every bright pixel in the front overlap is not a paint-alignment check.
    The useful same-camera locks on this drive are well under 2 px; the bad
    repeater locks sit at 7.5–9.8 px, next to the 10 px LK cap.
    """
    if stats.get("matches", 0) < 5:
        return False
    w, h = box_wh
    pivot = np.array([w / 2.0, h / 2.0], np.float32)
    shift = A[:, :2] @ pivot + A[:, 2] - pivot
    if float(np.linalg.norm(shift)) > FALLBACK_MAX_PX:
        return False
    if float(stats.get("after_cm", 0.0)) > 8.0:
        return False
    # When both views show a compact lane mark, reject a shift that walks that
    # mark off the front paint. Ignore sparse glare speckles.
    if (
        front_rgb is not None
        and warped_rgb is not None
        and front_mask is not None
        and np.any(front_mask)
        and float(np.linalg.norm(shift)) > 1.5
    ):
        front_gray = (
            cv.cvtColor(front_rgb, cv.COLOR_BGR2GRAY) if front_rgb.ndim == 3 else front_rgb
        )
        warp_gray = (
            cv.cvtColor(warped_rgb, cv.COLOR_BGR2GRAY)
            if warped_rgb.ndim == 3
            else warped_rgb
        )
        front_paint = front_mask & (front_gray > 140)
        if 12 <= int(front_paint.sum()) <= 0.18 * int(front_mask.sum()):
            near = cv.dilate(front_paint.astype("B"), np.ones((5, 5), "B")) > 0
            warp_paint = front_mask & (warp_gray > 140)
            if warp_paint.sum() >= 12 and float(near[warp_paint].mean()) < 0.35:
                return False
    return True


def dilate_opaque_color(bgr, alpha, radius=6):
    """Copy opaque asphalt into brown partial-alpha edge texels only.

    Banding scores alpha > 0.98 after a premultiplied resize, so rewriting every
    partial edge can move an opaque sample. Only red-cast asphalt with alpha
    below full coverage is filled. Opaque texels and paint stay put.
    """
    out = np.array(bgr, copy=True)
    alpha = np.asarray(alpha)
    opaque = alpha >= 255
    edge = (alpha > 0) & (alpha < 255)
    brown = chroma.red_cast_mask(out, edge)
    if not brown.any() or not opaque.any():
        return out
    dist, lab = cv.distanceTransformWithLabels(
        (~opaque).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(opaque)
    lut_y = np.zeros(int(lab.max()) + 1, np.int32)
    lut_x = np.zeros(int(lab.max()) + 1, np.int32)
    lut_y[lab[opaque]] = ys
    lut_x[lab[opaque]] = xs
    gray = cv.cvtColor(out, cv.COLOR_BGR2GRAY)
    reach = max(int(radius), 1)
    asphalt = cv.dilate(
        ((gray <= chroma.PAINT_GRAY) & opaque).astype(np.uint8),
        np.ones((2 * reach + 1, 2 * reach + 1), np.uint8),
    ) > 0
    ey, ex = np.nonzero(brown & (dist <= radius) & asphalt)
    if len(ey) == 0:
        return out
    sy = lut_y[lab[ey, ex]]
    sx = lut_x[lab[ey, ex]]
    src_ok = gray[sy, sx] <= chroma.PAINT_GRAY
    out[ey[src_ok], ex[src_ok]] = out[sy[src_ok], sx[src_ok]]
    return out


def _owner_pairs(labels):
    """Adjacent owner ids, each pair once and in id order."""
    pairs = set()
    left, right = labels[:, :-1], labels[:, 1:]
    cut = (left > 0) & (right > 0) & (left != right)
    for a, b in zip(left[cut].tolist(), right[cut].tolist()):
        pairs.add((a, b) if a < b else (b, a))
    up, down = labels[:-1, :], labels[1:, :]
    cut = (up > 0) & (down > 0) & (up != down)
    for a, b in zip(up[cut].tolist(), down[cut].tolist()):
        pairs.add((a, b) if a < b else (b, a))
    return sorted(pairs)


# Low-frequency gain. Sigma and the plateau are in export pixels. Full gain
# stays within EXPOSURE_INNER of the seam, then a smoothstep reaches 1 at
# the feather-band edge. The pass does not blend or shift pixels.
EXPOSURE_SIGMA = 8.0
EXPOSURE_INNER = 6.0


def match_repeater_exposure(bgr, labels, obs, radius=16, sigma=EXPOSURE_SIGMA, inner=EXPOSURE_INNER):
    """Match repeater exposure with a smooth gain on repeater-owned pixels.

    Each owner pair is scored on its own cut. A back|back cut is left alone.
    The gain is full beside the seam and tapers to 1 at the feather-band edge.
    The pass multiplies channels. It does not blend another photograph or move
    pixels. Paint is unchanged, including paint owned by a non-repeater camera.
    Repeater alignment stays off.
    """
    labels = np.asarray(labels)
    src = np.asarray(bgr)
    if labels.size == 0 or not obs:
        return src
    cams = [""] + [row.get("cam", "") for row in obs]
    repeaters = ("left_repeater", "right_repeater")
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    paint = cv.dilate((gray > chroma.PAINT_GRAY).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    logy = np.log(gray.astype(np.float32) + 4.0)
    asphalt = (labels > 0) & ~paint & (gray >= chroma.ASPHALT_MIN) & (gray <= chroma.PAINT_GRAY)
    scale = np.ones(labels.shape, np.float32)
    claimed = np.zeros(labels.shape, bool)
    for a, b in _owner_pairs(labels):
        if a >= len(cams) or b >= len(cams):
            continue
        cam_a, cam_b = cams[a], cams[b]
        if cam_a not in repeaters and cam_b not in repeaters:
            continue
        seam = np.zeros(labels.shape, bool)
        seam[:, 1:] |= ((labels[:, :-1] == a) & (labels[:, 1:] == b)) | (
            (labels[:, :-1] == b) & (labels[:, 1:] == a)
        )
        seam[1:, :] |= ((labels[:-1, :] == a) & (labels[1:, :] == b)) | (
            (labels[:-1, :] == b) & (labels[1:, :] == a)
        )
        if not seam.any():
            continue
        dist = cv.distanceTransform((~seam).astype(np.uint8), cv.DIST_L2, 5)
        near_a = asphalt & (labels == a) & (dist <= radius)
        near_b = asphalt & (labels == b) & (dist <= radius)
        if int(near_a.sum()) < 12 or int(near_b.sum()) < 12:
            continue
        both = cam_a in repeaters and cam_b in repeaters
        sides = []
        if both:
            delta = 0.5 * float(np.median(logy[near_b]) - np.median(logy[near_a]))
            sides.append((a, delta))
            sides.append((b, -delta))
        elif cam_a in repeaters:
            sides.append((a, float(np.median(logy[near_b]) - np.median(logy[near_a]))))
        else:
            sides.append((b, float(np.median(logy[near_a]) - np.median(logy[near_b]))))
        span = max(float(radius) - float(inner), 1e-3)
        t = np.clip((dist - float(inner)) / span, 0, 1)
        taper = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
        for oid, delta in sides:
            gain = float(np.clip(np.exp(delta), 0.88, 1.12))
            if abs(gain - 1.0) < 0.005:
                continue
            band = (labels == oid) & ~claimed & (dist <= radius)
            weight = np.where(band, taper, 0).astype(np.float32)
            # Blur the taper, not a flat mask. Dividing a blurred mask by the
            # same blurred mask would make the gain constant across the band.
            num = cv.GaussianBlur(weight, (0, 0), float(sigma))
            den = cv.GaussianBlur(band.astype(np.float32), (0, 0), float(sigma))
            field = np.divide(num, np.maximum(den, 1e-6)) * taper
            take = band & ~paint
            scale[take] = 1.0 + (gain - 1.0) * np.clip(field[take], 0, 1)
            claimed |= band
    out = src.astype(np.float32) * scale[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def feather_strip(rgb, labels, other, radius=6):
    """Multi-band blend across ownership cuts. Paint stays with its owner."""
    seam = np.zeros(labels.shape, bool)
    seam[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    seam[1:, :] |= labels[1:, :] != labels[:-1, :]
    if not seam.any():
        return rgb
    dist = cv.distanceTransform((~seam).astype(np.uint8), cv.DIST_L2, 5)
    weight = np.clip(1.0 - dist / float(radius), 0, 1) * 0.5
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    paint = cv.dilate((gray > 118).astype("B"), np.ones((3, 3), "B")) > 0
    # A neighbour that sampled off the camera is black. Do not feather that in.
    paint |= cv.cvtColor(other, cv.COLOR_BGR2GRAY) < 8
    weight[paint] = 0
    low_a = cv.GaussianBlur(rgb, (0, 0), 2.0).astype(np.float32)
    low_b = cv.GaussianBlur(other, (0, 0), 2.0).astype(np.float32)
    high = rgb.astype(np.float32) - low_a
    mix_low = low_a * (1.0 - weight[..., None]) + low_b * weight[..., None]
    weight_hi = np.clip(1.0 - dist / max(radius * 0.45, 1.0), 0, 1) * 0.35
    weight_hi[paint] = 0
    mix_high = high * (1.0 - weight_hi[..., None]) + (
        other.astype(np.float32) - low_b
    ) * weight_hi[..., None]
    return np.clip(mix_low + mix_high + 0.5, 0, 255).astype(np.uint8)


def along_track_gain(lum, smooth=2.0):
    """Bounded, smooth gain that pulls along-track asphalt toward a slow trend."""
    lum = np.asarray(lum, np.float32)
    target = gaussian_filter1d(lum, smooth, mode="nearest")
    gain = np.clip(target / np.maximum(lum, 1.0), 0.90, 1.10)
    gain = gaussian_filter1d(gain, max(smooth * 0.5, 0.8), mode="nearest")
    return np.clip(gain, 0.90, 1.10).astype(np.float32)


TRACK_GAIN = None


def fit_track_gain(canvas):
    """Along-track asphalt gain, sampled later by export tiles."""
    if driven_line() is None:
        return None
    alongs, lums = [], []
    for (i, j), tile in canvas.tiles.items():
        ok = (tile["ok"] > 0) & (tile["id"] > 0)
        if not ok.any():
            continue
        yy, xx = np.nonzero(ok)
        xy = np.stack([(i * N + xx + 0.5) * C, (j * N + yy + 0.5) * C], -1)
        along, side = road_position(xy)
        lum = cv.cvtColor(tile["rgb"], cv.COLOR_BGR2GRAY).astype("f")[ok]
        near = np.abs(side) < 2.8
        if near.any():
            alongs.append(along[near])
            lums.append(lum[near])
    if not alongs:
        return None
    along = np.concatenate(alongs)
    lum = np.concatenate(lums)
    step = 0.4
    origin_s = float(np.min(along))
    bins = np.floor((along - origin_s) / step).astype(int)
    nbin = int(bins.max()) + 1
    profile = np.full(nbin, np.nan, np.float32)
    for b in range(nbin):
        sel = bins == b
        if sel.sum() >= 8:
            profile[b] = np.median(lum[sel])
    known = np.isfinite(profile)
    if known.sum() < 4:
        return None
    filled = profile.copy()
    filled[~known] = np.interp(np.flatnonzero(~known), np.flatnonzero(known), profile[known])
    gain = along_track_gain(filled, smooth=6.0)

    def sample(origin, size, cell):
        yy, xx = np.mgrid[0:size, 0:size]
        xy = origin + (np.stack((xx, yy), -1) + 0.5) * cell
        s, _ = road_position(xy)
        idx = np.clip((s - origin_s) / step, 0, len(gain) - 1.001)
        i0 = idx.astype(int)
        f = (idx - i0).astype(np.float32)
        return gain[i0] * (1.0 - f) + gain[np.minimum(i0 + 1, len(gain) - 1)] * f

    return sample


def integrate(canvas, obs, r, chunk):
    box, rgb, q, sem, rgb_reg = chunk
    x, y, w, h = box
    old = canvas.get(box)
    old_reg = REG.get(box)
    if not old_reg.any():
        old_reg = old["rgb"]
    oq = old["q"].astype("f")
    ov = (oq > 0) & (q > 0)
    # Register on the uncorrected photographs. Flat-field colours stay on the
    # canvas for seam cuts; using them for LK moved held-out front paint.
    A, stats = registration(old_reg, rgb_reg, ov, r["cam"])
    # A mixed canvas often already holds another camera, so rear/side LK fails even
    # when the same lens's previous strip still matches. Lock to that strip instead.
    if (
        r["cam"] != "front"
        and stats.get("matches", 0) < 5
        and r["cam"] in PREV
    ):
        prev_box, prev_rgb, prev_q, prev_reg = PREV[r["cam"]]
        old_s, rgb_s, ov_s, origin = place_overlap(
            prev_box, prev_reg, prev_q, box, rgb_reg, q
        )
        A2, stats2 = registration(old_s, rgb_s, ov_s, r["cam"])
        if stats2.get("matches", 0) >= 5:
            # Union-grid affine -> current-box pixels. Translation is unchanged;
            # a small rotation is re-expressed about the current box origin.
            origin = np.array(origin, float)
            R = A2[:, :2]
            candidate = A2.copy()
            candidate[:, 2] = R @ origin + A2[:, 2] - origin
            stats2 = dict(stats2)
            stats2["fallback"] = "same-camera"
            front_ids = [i + 1 for i, row in enumerate(obs) if row["cam"] == "front"]
            front_mask = ov & np.isin(old["id"], front_ids) if front_ids else None
            warped = cv.warpAffine(
                rgb, candidate, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
            if accept_fallback(
                candidate,
                stats2,
                (w, h),
                front_rgb=old["rgb"] if front_mask is not None else None,
                warped_rgb=warped if front_mask is not None else None,
                front_mask=front_mask,
            ):
                A = candidate
                stats = stats2
            else:
                stats = dict(stats)
                stats["fallback_rejected"] = True
    if lane_lock_enabled():
        A, stats = _lane_lock(old_reg, rgb_reg, ov, A, stats, r, box)
    pivot = np.array([w / 2, h / 2])
    shift = A[:, :2] @ pivot + A[:, 2] - pivot
    r["pivot"] = list((np.array([x, y]) + pivot + 0.5) * C)
    r["A"] = np.c_[A[:, :2], shift * C].tolist()
    r["registration"] = stats
    warp = lambda im, flag: cv.warpAffine(
        im, A, (w, h), flags=flag | cv.WARP_INVERSE_MAP
    )
    rgb = warp(rgb, cv.INTER_LINEAR)
    rgb_reg = warp(rgb_reg, cv.INTER_LINEAR)
    q = warp(q, cv.INTER_NEAREST)
    sem = warp(sem, cv.INTER_NEAREST)
    PREV[r["cam"]] = (box, rgb.copy(), q.copy(), rgb_reg.copy())
    ov = (oq > 0) & (q > 0)
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    night = float(np.median(gray[ov])) < 78 if ov.any() else False
    valid = (
        ov
        & (gray > (16 if night else 35))
        & (gray < (214 if night else 190))
        & (cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((3, 3), "B")) < (22 if night else 14))
        & ~glare_mask(rgb)
    )
    if valid.sum() > 75:
        lo, hi = (0.86, 1.14) if night else (0.90, 1.10)
        gain = np.clip(
            np.median((old["rgb"][valid][::4] + 1.0) / (rgb[valid][::4] + 1.0), axis=0),
            lo,
            hi,
        )
        r["gain"] = (0.82 * gain + 0.18).tolist()
        rgb = np.uint8(np.clip(rgb * np.array(r["gain"]) + 0.5, 0, 255))
    # Agreeing second observation also admits flat non-road regions. Semantic road
    # already carries the fitted ground prior or comes from the actual exposed pixels.
    agreement = ov & (np.max(abs(old["rgb"].astype("i2") - rgb), 2) < 15)
    agreement = cv.blur(agreement.astype("f"), (5, 5)) > 0.72
    sel = seam(rgb, old["rgb"], q, oq)
    sok = (sem > 0) | agreement
    existing = old["ok"].astype(bool)
    sel &= sok | ~existing
    old["ok"][agreement] = 1
    old["id"][sel] = len(obs) + 1
    old["rgb"][sel] = rgb[sel]
    old["q"][sel] = q[sel]
    old["ok"][sel] = sok[sel]
    old_reg[sel] = rgb_reg[sel]
    canvas.put(box, old)
    REG.put(box, old_reg, old["id"])
    obs.append(r)


def export_tile(k, canvas, obs, edge=None, guard=None, grade=None):
    i, j = k  # Lower detail for tiles with no narrow-camera photograph.
    ids = np.unique(canvas.tiles[k]["id"])
    fine = any(obs[id - 1]["cam"] == "front" for id in ids if id)
    z = 4 if fine else 2
    cell = C / z
    pix = N * z
    g = G
    origin = np.array([i, j]) * M - g * cell
    size = pix + g * 2
    lc = int(np.ceil(g / z)) + (24 if edge else 4)
    a = canvas.get((i * N - lc, j * N - lc, N + 2 * lc, N + 2 * lc))
    valid = (a["ok"] > 0) & (a["id"] > 0)
    inside = valid[lc : lc + N, lc : lc + N]
    if not inside.any():
        return None
    # A shared coarse signed-distance field softens only the verified support edge.
    di = cv.distanceTransform(valid.astype("B"), cv.DIST_L2, 5)
    do = cv.distanceTransform((~valid).astype("B"), cv.DIST_L2, 5)
    alpha = np.clip((di - do - 0.5) / 2, 0, 1)
    if edge is not None:
        alpha = edge(a, valid, (i * N - lc, j * N - lc), di, do)
    crop = lc * z - g
    up = lambda a, method: cv.resize(
        a, (a.shape[1] * z, a.shape[0] * z), interpolation=method
    )[crop : crop + size, crop : crop + size]
    alpha = np.uint8(255 * up(alpha, cv.INTER_LINEAR))
    labels = up(a["id"].astype("f"), cv.INTER_NEAREST).astype("i")
    alpha[labels == 0] = 0
    out = np.zeros((size, size, 4), "B")
    out[:, :, 3] = alpha
    for id in np.unique(labels[alpha > 0]):
        ys, xs = np.nonzero((labels == id) & (alpha > 0))
        x, y = xs.min(), ys.min()
        ww, hh = xs.max() - x + 1, ys.max() - y + 1
        r = obs[id - 1]
        uv = uvgrid(
            r, origin + np.array([x, y]) * cell, (ww, hh), cell, 4 if fine else 2
        )
        rgb = photo(r, uv, False, lighting=True)
        if "field" in r:
            Y, X = np.mgrid[y : y + hh, x : x + ww]
            xy = origin + (np.stack((X, Y), -1) + 0.5) * cell
            rgb = np.uint8(np.clip(rgb * localfield(r, xy, "gain") + 0.5, 0, 255))
        cam = inputs()[1][r["cam"]]
        covered = cam.mask_at(uv)[ys - y, xs - x]
        out[ys[covered], xs[covered], :3] = rgb[ys[covered] - y, xs[covered] - x, ::-1]
        if guard is not None:
            accepted = guard(r, uv, ys - y, xs - x, k)
            out[ys[~accepted], xs[~accepted]] = 0
    owners = [int(v) for v in np.unique(labels[alpha > 0]) if v]
    holes = (alpha > 0) & (np.max(out[:, :, :3], axis=2) < 8)
    if holes.any():
        for oid in owners:
            if not holes.any():
                break
            r = obs[oid - 1]
            uv = uvgrid(r, origin, (size, size), cell, 4 if fine else 2)
            rgb = photo(r, uv, False, lighting=True)
            if "field" in r:
                Y, X = np.mgrid[0:size, 0:size]
                xy = origin + (np.stack((X, Y), -1) + 0.5) * cell
                rgb = np.uint8(np.clip(rgb * localfield(r, xy, "gain") + 0.5, 0, 255))
            cam = inputs()[1][r["cam"]]
            take = holes & cam.mask_at(uv) & (np.max(rgb, axis=2) >= 8)
            out[take, :3] = rgb[take][:, ::-1]
            holes &= ~take
    if len(owners) > 1:
        owner_rgb = {}
        for oid in owners:
            r = obs[oid - 1]
            uv = uvgrid(r, origin, (size, size), cell, 4 if fine else 2)
            rgb = photo(r, uv, False, lighting=True)
            if "field" in r:
                Y, X = np.mgrid[0:size, 0:size]
                xy = origin + (np.stack((X, Y), -1) + 0.5) * cell
                rgb = np.uint8(np.clip(rgb * localfield(r, xy, "gain") + 0.5, 0, 255))
            owner_rgb[oid] = rgb[:, :, ::-1]
        other = out[:, :, :3].copy()
        nearest = labels.copy()
        best = np.full(labels.shape, 1e6, np.float32)
        for oid in owners:
            dist = cv.distanceTransform((labels != oid).astype(np.uint8), cv.DIST_L2, 5)
            take = (alpha > 0) & (labels != oid) & (dist < best)
            best[take] = dist[take]
            nearest[take] = oid
        band = (alpha > 0) & (nearest != labels) & (best <= 10)
        for oid in owners:
            take = band & (nearest == oid)
            other[take] = owner_rgb[oid][take]
        out[:, :, :3] = feather_strip(out[:, :, :3], labels, other, radius=10)
    # Dilate stays before the gains. Neutralize runs before repeater exposure
    # so a later gain cannot change which pixels the red-cast mask selects.
    if not skip_export_pass(SKIP_DILATE):
        out[:, :, :3] = dilate_opaque_color(out[:, :, :3], out[:, :, 3])
    if TRACK_GAIN is not None:
        gain = TRACK_GAIN(origin, size, cell)
        out[:, :, :3] = np.clip(out[:, :, :3] * gain[..., None] + 0.5, 0, 255)
    if roadgain_grid() is not None:
        out[:, :, :3] = np.clip(out[:, :, :3] * roadgain(origin, size, cell)[..., None] + 0.5, 0, 255)
    # Partial-alpha texels are scored by the original brown metric. Opaque-only
    # brown already passed when neutralize skipped alpha <= 250.
    if not skip_export_pass(SKIP_NEUTRALIZE):
        covered = out[:, :, 3] > 0
        bgr = chroma.neutralize_asphalt(out[:, :, 2::-1], covered)
        out[:, :, :3] = bgr[:, :, ::-1]
    if not skip_export_pass(SKIP_EXPOSURE):
        out[:, :, :3] = match_repeater_exposure(out[:, :, :3], labels, obs)
    if grade is not None:
        grade(out, k, origin, cell)
    import io

    bio = io.BytesIO()
    Image.fromarray(out).save(bio, "WEBP", quality=92, method=3, exact=True)
    data = bio.getvalue()
    name = f"tiles/{i}_{j}_{hashlib.sha256(data).hexdigest()[:12]}.webp"
    path = OUT / name
    if not path.exists():
        path.write_bytes(data)
    axis = np.linspace(0, M, 9)
    xx, yy = np.meshgrid(i * M + axis, j * M + axis)
    zs = height(np.stack((xx, yy), -1))
    return dict(
        id=f"{i}_{j}",
        bounds=np.round([i * M, j * M, (i + 1) * M, (j + 1) * M], 5).tolist(),
        pixels=pix,
        gutter=g,
        texelSize=cell,
        texture=name,
        bytes=len(data),
        grid=dict(rows=9, cols=9, z=zs.round(5).ravel().tolist()),
    )


def run(t0, t1, workers):
    W.mkdir(parents=True, exist_ok=True)
    (W / "state").mkdir(exist_ok=True)
    (OUT / "tiles").mkdir(parents=True, exist_ok=True)
    canvas = Canvas()
    obs = []
    manifest = {}
    phases = []
    PREV.clear()
    REG.tiles.clear()
    if FLAT and not (W / "flatfield.npz").exists():
        if (W / "observations.json").exists():
            raise ValueError("GT_FLATFIELD=1 needs a fresh GT_WORK: this state was built without it")
        fit_flatfields(workers)
    if (W / "observations.json").exists():
        obs = read(W / "observations.json")
        prior = read(OUT / "ground.json")
        phases = prior["intervals"]
        manifest = {v["id"]: v for v in prior["tiles"]}
        for p in (W / "state").glob("*.npy"):
            canvas.tiles[tuple(map(int, p.stem.split("_")))] = np.load(p)
    seen = {(r["cam"], r["n"]) for r in obs}
    rows = [r for r in schedule(t0, t1) if (r["cam"], r["n"]) not in seen]
    print("start", t0, t1, "sources", len(rows), flush=True)
    ts = time.monotonic()
    with ThreadPoolExecutor(workers) as ex:
        for j in range(0, len(rows), workers * 2):
            batch = rows[j : j + workers * 2]
            for r, chunk in zip(batch, ex.map(coarse, batch)):
                integrate(canvas, obs, r, chunk)
            if j % (workers * 24) == 0:
                print(
                    "source",
                    j,
                    rows[j]["cam"],
                    len(canvas.tiles),
                    "elapsed",
                    round(time.monotonic() - ts),
                    flush=True,
                )
    dirty = {
        k
        for i, j in canvas.dirty
        for k in [(i + dx, j + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        if k in canvas.tiles
    }
    print("export", len(dirty), flush=True)
    global TRACK_GAIN
    TRACK_GAIN = fit_track_gain(canvas)
    with ThreadPoolExecutor(workers) as ex:
        for item in ex.map(lambda k: export_tile(k, canvas, obs), sorted(dirty)):
            if item:
                manifest[item["id"]] = item
    for i, j in canvas.dirty:
        np.save(W / "state" / f"{i}_{j}.npy", canvas.tiles[i, j])
    dump(W / "observations.json", obs)
    dump(W / "lane-lock-summary.json", lane_lock_summary(obs))
    if [t0, t1] not in phases:
        phases.append([t0, t1])
    tiles = sorted(manifest.values(), key=lambda e: e["id"])
    dump(
        OUT / "ground.json",
        dict(
            format="reality-ground",
            version=1,
            colour="camera-rgb-code",
            alpha="straight-coverage",
            mips="viewer-generated",
            hideGroundSplats=dict(
                layer="ground", opaqueAlpha=0.98, heightTolerance=0.20
            ),
            intervals=phases,
            tiles=tiles,
        ),
    )
    print(
        "published",
        len(tiles),
        sum(t["bytes"] for t in tiles),
        "elapsed",
        round(time.monotonic() - ts),
        flush=True,
    )


if __name__ == "__main__":
    require_render_host()
    p = argparse.ArgumentParser()
    p.add_argument("start", type=float)
    p.add_argument("end", type=float)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.start, a.end, a.workers)
