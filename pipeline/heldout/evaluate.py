"""Reproject a built scene into photographs it never used, and say where and why it is wrong.

    RS_HOLDOUT=2.5:0.5:2.25 python pipeline/run/drive.py run CLIPS --name X --quality preview --rig stored
    cd work/drives/X/<key>
    RS_HOLDOUT=2.5:0.5:2.25 python -m pipeline.heldout.evaluate --out /private/report

Run it from a drive workspace (needs data/, calib/, poses/, masks/, photo/ and the ground atlas). Output is
numbers only unless --panels is given; panels show the footage, so keep them private. See README.md here.
"""

import argparse
import ctypes as ct
import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from pipeline.common.cams import CAMS
from pipeline.common.render_target import require_render_host
from pipeline.common.holdout import held, parse
from pipeline.common.rig import T_world_cam, Trajectory, frame_table, load_rig
from pipeline.photo.model import Photometry
from pipeline.road.scene import reader

REGIONS = ("road_path", "road_beside", "upright")
PATH_HALF = 1.9  # metres either side of the driven line: the strip the car itself covers and lights
MAX_RANGE = 40.0
LIT = (16, 12)  # columns, rows of the per-camera static light field
FLOOR = 4.0  # code values added before a log, as the night noise floor


def read(path):
    return json.loads(Path(path).read_text())


class Atlas:
    """The exported ground textures on the mesh the viewer draws."""

    def __init__(self, folder, texel=0.02):
        self.folder = Path(folder)
        self.texel = texel
        self.tiles = {}
        for tile in read(self.folder / "ground.json")["tiles"]:
            x0, y0, x1, _ = tile["bounds"]
            self.size = x1 - x0
            self.tiles[round(x0 / self.size), round(y0 / self.size)] = tile

    @lru_cache(256)
    def texture(self, key):
        tile = self.tiles[key]
        im = cv.imread(str(self.folder / tile["texture"]), cv.IMREAD_UNCHANGED)
        if im.shape[2] == 3:  # a fully opaque tile is stored without alpha
            im = cv.cvtColor(im, cv.COLOR_BGR2BGRA)
        g = tile["gutter"]
        im = im[g : g + tile["pixels"], g : g + tile["pixels"]].astype("f")
        im[:, :, :3] *= im[:, :, 3:] / 255
        n = round(self.size / self.texel)
        return cv.copyMakeBorder(
            cv.resize(im, (n, n), interpolation=cv.INTER_AREA), 1, 1, 1, 1, cv.BORDER_REPLICATE
        )

    def _each(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        with np.errstate(invalid="ignore"):
            key = np.floor(np.nan_to_num(xy, nan=1e7) / self.size).astype(int)
        order = np.lexsort((key[:, 1], key[:, 0]))
        cuts = np.flatnonzero(np.any(np.diff(key[order], axis=0), axis=1)) + 1
        for ix in np.split(order, cuts):
            k = tuple(key[ix[0]]) if len(ix) else None
            if k in self.tiles:
                yield k, ix, xy[ix] - np.array(k) * self.size

    def colour(self, xy):
        """BGR code values and opacity 0..1."""
        shape = np.shape(xy)[:-1]
        out = np.zeros((int(np.prod(shape)), 4), "f")
        for k, ix, local in self._each(xy):
            uv = (local / self.texel + 0.5).astype("f")
            for a in range(0, len(ix), 30000):
                s = np.s_[a : a + 30000]
                out[ix[s]] = cv.remap(self.texture(k), uv[s][:, None], None, cv.INTER_LINEAR)[:, 0]
        alpha = out[:, 3] / 255
        rgb = out[:, :3] / np.maximum(alpha, 1e-3)[:, None]
        return rgb.reshape(shape + (3,)), alpha.reshape(shape)

    def height(self, xy):
        shape = np.shape(xy)[:-1]
        out = np.full(int(np.prod(shape)), np.nan, "f")
        for k, ix, local in self._each(xy):
            grid = self.tiles[k]["grid"]
            z = np.array(grid["z"], "f").reshape(grid["rows"], grid["cols"])
            uv = (local / self.size * (grid["cols"] - 1)).astype("f")
            for a in range(0, len(ix), 30000):
                s = np.s_[a : a + 30000]
                out[ix[s]] = cv.remap(z, uv[s][:, None], None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)[:, 0]
        return out.reshape(shape)


class Splats:
    """The scene's Gaussians through the repository's CPU fisheye rasteriser (pipeline/livemap/raster.cpp)."""

    def __init__(self, scene, library):
        self.lib = ct.CDLL(str(Path(library).resolve())).raster
        P, I = ct.c_void_p, ct.c_int
        self.lib.argtypes = [P, I, ct.c_float, I, P, P, I, I, I, P]
        meta = read(Path(scene) / "map.json")
        self.t = float(meta["t_end"]) - 0.01
        parts = []
        for tile in meta["tiles"]:
            a = np.asarray(reader(Path(scene) / tile["file"]))
            a = a[(a[:, 17] <= self.t) & (a[:, 18] > self.t)]
            parts.append(np.column_stack([a, np.full(len(a), tile["layer"] == "objects", "f")]))
        self.pts = np.concatenate(parts).astype("f")
        self.objects = int(self.pts[:, 24].sum())

    def draw(self, cam, T, size):
        w, h = size
        near = ((self.pts[:, :2] - T[16, :2, 3]) ** 2).sum(1) < 100**2
        pts = np.ascontiguousarray(self.pts[near])
        out = np.zeros((h, w, 6), "f")
        sx, sy = w / cam.width, h / cam.height
        k = np.ascontiguousarray(np.r_[cam.params[:4] * [sx, sy, sx, sy], cam.params[4:]], "d")
        T = np.ascontiguousarray(T, "d")
        self.lib(pts.ctypes.data, len(pts), self.t, 0, T.ctypes.data, k.ctypes.data, 1, w, h, out.ctypes.data)
        alpha = out[:, :, 3]
        return out[:, :, 2::-1] / np.maximum(alpha, 1e-3)[..., None], alpha, out[:, :, 5]


def smooth(value, weight, sigma):
    """Normalised Gaussian blur of the values that have weight."""
    w = cv.GaussianBlur(weight.astype("f"), (0, 0), sigma)
    v = cv.GaussianBlur(np.where(weight, value, 0).astype("f"), (0, 0), sigma)
    return np.where(w > 1e-3, v / np.maximum(w, 1e-3), 0)


class View:
    """One photograph, its regions and the ground point behind every pixel."""

    def __init__(self, ctx, cam, n, t):
        self.cam, self.n, self.t = cam, n, t
        C = ctx.rig[cam]
        w, h = ctx.size
        x, y = np.meshgrid((np.arange(w) + 0.5) * C.width / w, (np.arange(h) + 0.5) * C.height / h)
        uv = np.stack([x, y], -1)
        im = cv.resize(cv.imread(f"data/drive/frames/{cam}/{n:06d}.jpg"), (w, h), interpolation=cv.INTER_AREA)
        self.photo = ctx.photometry.apply(cam, n, im[:, :, ::-1])[:, :, ::-1].astype("f")
        self.clipped = im.max(2) >= 250
        mask = {
            k: cv.resize(
                (cv.imread(f"masks/{k}/{cam}/{n:06d}.png", -1) != 0).astype("B"), (w, h), interpolation=cv.INTER_NEAREST
            )
            for k in ("road", "sky", "dyn")
        }
        body = C.mask_at(uv)
        body = cv.erode(body.astype("B"), np.ones((5, 5), "B"), borderValue=0) > 0
        still = body & (cv.dilate(mask["dyn"], np.ones((9, 9), "B")) == 0)
        self.T = T_world_cam(C, t, np.linspace(0, C.height, 33), ctx.traj)
        rows = np.clip((np.arange(h) + 0.5) * 32 / h, 0, 32).round().astype(int)
        ray = np.einsum("hij,hwj->hwi", self.T[rows, :3, :3], np.nan_to_num(C.unproject(uv)))
        origin = self.T[rows, :3, 3][:, None]
        down = ray[..., 2] < -1e-3
        # Meet the drawn mesh, starting from the road under the car.
        z = np.full((h, w), ctx.ground_z(t), "f")
        for _ in range(4):
            dist = np.where(down, (z - origin[..., 2]) / np.where(down, ray[..., 2], -1), np.nan)
            self.xy = origin[..., :2] + dist[..., None] * ray[..., :2]
            new = ctx.atlas.height(self.xy)
            z = np.where(np.isfinite(new), new, z)
        reach = np.linalg.norm(self.xy - self.T[16, :2, 3], axis=-1)
        ground = down & (reach < MAX_RANGE) & (reach > 1.0)
        side = np.full((h, w), np.inf)
        side[ground] = ctx.path.query(self.xy[ground])[0]
        road = still & ground & (mask["road"] > 0)
        self.region = {
            "road_path": road & (side <= PATH_HALF),
            "road_beside": road & (side > PATH_HALF),
            "upright": still & (mask["road"] == 0) & (mask["sky"] == 0),
        }
        self.reach = reach


class Context:
    def __init__(self, atlas, size):
        self.rig = load_rig()
        self.traj = Trajectory()
        self.photometry = Photometry("stitched-ground-v2", root=".")  # like every other input here, not the shell's RS
        self.atlas = Atlas(atlas)
        self.size = size
        ts = np.arange(self.traj.t[0], self.traj.t[-1], 0.02)
        T = self.traj.T_world_ego(ts)
        self.path = cKDTree(T[:, :2, 3])
        self.path_xy = T[:, :2, 3]
        self.path_t = ts

    def ground_z(self, t):
        T = self.traj.T_world_ego(t)
        n, h = self.traj.ground_plane(t)
        return float((T[:3, :3] @ (-n * h) + T[:3, 3])[2])


def candidates(cam):
    """Frames with their own masks, split into held-out and training."""
    have = [{int(p.stem) for p in Path("masks", k, cam).glob("*.png")} for k in ("road", "sky", "dyn")]
    rows = [r for r in frame_table(cam) if r["n"] in set.intersection(*have)]
    test = [r for r in rows if held(r["t"])]
    train = [r for r in rows if not held(r["t"], margin=0.11)]
    return test, train


def log(image):
    return np.log(np.maximum(image, 0) + FLOOR)


def light_field(ctx, cam, rows):
    """Median log(photo / atlas) per image cell over training frames: light fixed to the camera."""
    w, h = ctx.size
    cell = (np.arange(h)[:, None] * LIT[1] // h) * LIT[0] + np.arange(w)[None] * LIT[0] // w
    cells, values = [], []
    for r in rows:
        v = View(ctx, cam, r["n"], r["t"])
        rgb, alpha = ctx.atlas.colour(v.xy)
        ok = (v.region["road_path"] | v.region["road_beside"]) & (alpha > 0.98) & ~v.clipped
        cells.append(cell[ok])
        values.append((log(v.photo) - log(rgb))[ok].mean(1))
    cells, values = np.concatenate(cells), np.concatenate(values)
    field = np.zeros(LIT[0] * LIT[1], "f")
    known = np.zeros(LIT[0] * LIT[1], bool)
    for c in np.unique(cells):
        q = values[cells == c]
        if len(q) >= 200:
            field[c], known[c] = np.median(q), True
    grid = smooth(field.reshape(LIT[::-1]), known.reshape(LIT[::-1]), 0.8)
    return cv.resize(grid, (w, h), interpolation=cv.INTER_CUBIC)


def displacement(photo, drawn, valid, metres):
    """Ground shift between two orthographic patches, or None where neither has a readable marking."""
    if valid.mean() < 0.97:
        return None
    band = lambda a: cv.GaussianBlur(a, (0, 0), 1.0) - cv.GaussianBlur(a, (0, 0), 6.0)
    a, b = band(photo), band(drawn)
    if a.std() < 0.05 or b.std() < 0.05:
        return None
    # A lone straight line only fixes the shift across it; the reported length is along the best-fixed axis.
    gy, gx = np.gradient(b)
    J = np.array([[(gx * gx).mean(), (gx * gy).mean()], [(gx * gy).mean(), (gy * gy).mean()]])
    axis = np.linalg.eigh(J)[1][:, 1]
    reach = 10
    core = b[reach:-reach, reach:-reach]
    score = cv.matchTemplate(a.astype("f"), core.astype("f"), cv.TM_CCOEFF_NORMED)
    dy, dx = np.unravel_index(score.argmax(), score.shape)
    if score.max() < 0.6 or min(dx, dy) == 0 or max(dx, dy) == 2 * reach:
        return None
    return float(abs(axis @ [dx - reach, dy - reach]) * metres), float(score.max())


def paint(ctx, view, metres=0.04, side=64, keyed=False, cells=None):
    """Marking displacement on 2.56 m road patches of one photograph.

    `cells` scores those ground patches. The default still takes every road
    patch this photograph sees.
    """
    C = ctx.rig[view.cam]
    road = (view.region["road_path"] | view.region["road_beside"]) & (view.reach < 18)
    span = metres * side
    grey = lambda im: log(im).mean(-1).astype("f")
    w, h = ctx.size
    out = []
    full = cv.imread(f"data/drive/frames/{view.cam}/{view.n:06d}.jpg")
    full = ctx.photometry.apply(view.cam, view.n, full[:, :, ::-1])[:, :, ::-1]
    if cells is None:
        cells = np.unique(np.floor(view.xy[road] / span).astype(int), axis=0)
    for i, j in cells:
        x, y = np.meshgrid(np.arange(side), np.arange(side))
        xy = np.array([i, j]) * span + (np.stack([x, y], -1) + 0.5) * metres
        X = np.concatenate([xy, ctx.atlas.height(xy)[..., None]], -1)
        row = np.full((side, side), 16)
        for _ in range(3):
            T = view.T[row]
            uv, ok = C.project(np.einsum("hwji,hwj->hwi", T[..., :3, :3], np.nan_to_num(X) - T[..., :3, 3]))
            row = np.clip(np.nan_to_num(uv[..., 1]) * 32 / C.height, 0, 32).round().astype(int)
        px = np.clip((uv * [w / C.width, h / C.height]).astype(int), 0, [w - 1, h - 1])
        rgb, alpha = ctx.atlas.colour(xy)
        ok &= np.isfinite(X[..., 2]) & (alpha > 0.98) & road[px[..., 1], px[..., 0]]
        shot = cv.remap(full, (uv - 0.5).astype("f"), None, cv.INTER_LINEAR)
        found = displacement(grey(shot), grey(rgb), ok, metres)
        if found:
            lateral = ctx.path.query(xy.mean((0, 1)))[0]
            region = "road_path" if lateral <= PATH_HALF else "road_beside"
            if keyed:
                out.append((found[0] * 100, region, (int(view.n), int(i), int(j))))
            else:
                out.append((found[0] * 100, region))
    return out


def score(ctx, view, field, splats=None):
    rgb, alpha = ctx.atlas.colour(view.xy)
    drawn = np.where((alpha > 0.5)[..., None], rgb, 0)
    seen = alpha > 0.5
    objects = np.zeros_like(alpha)
    if splats is not None:
        colour, cover, objects = splats.draw(ctx.rig[view.cam], view.T, ctx.size)
        fill = ~seen & (cover > 0.5)
        drawn[fill] = colour[fill]
        front = objects > 0.5
        drawn[front] = colour[front]
        seen = seen | fill
    ratio = (log(view.photo) - log(drawn)).mean(-1)
    out = {}
    for name, region in view.region.items():
        if region.sum() < 400:
            continue
        ok = region & ((objects > 0.5) if name == "upright" else seen)
        e = dict(pixels=int(region.sum()), coverage=float(ok.sum() / region.sum()))
        e["clipped"] = float(view.clipped[region].mean())
        if ok.sum() >= 400:
            use = ok & ~view.clipped
            r = ratio[use]
            lit = (ratio - field)[use] if name != "upright" else r
            broad = smooth(ratio, use, ctx.size[0] / 24)[use]
            err = np.abs(view.photo - drawn)[use].mean(-1)
            e.update(
                abs_code=float(err.mean()),
                psnr=float(-10 * np.log10(max(1e-9, ((view.photo - drawn)[use] ** 2).mean() / 255**2))),
                log_rms=float(np.sqrt((r**2).mean())),
                lit_rms=float(np.sqrt((lit**2).mean())),
                broad_rms=float(np.sqrt((broad**2).mean())),
                detail_rms=float(np.sqrt(((r - broad) ** 2).mean())),
                extra_light=float((lit > np.log(1.5)).mean()),
                missing_light=float((lit < -np.log(1.5)).mean()),
            )
        out[name] = e
    return out, drawn


def seams(ctx, state):
    """Brightness step where the source photograph changes, beside the same step inside one photograph."""
    obs = read(Path(state) / "observations.json")
    cams = np.array([CAMS.index(o["cam"]) for o in obs])
    steps, plain, pairs = [], [], []
    for p in sorted((Path(state) / "state").glob("*.npy")):
        a = np.load(p)
        ids, ok = a["id"], a["ok"] > 0
        i, j = map(int, p.stem.split("_"))
        n = len(a)
        cell = ctx.atlas.size / n
        x, y = np.meshgrid((np.arange(n) + 0.5) * cell + i * ctx.atlas.size, (np.arange(n) + 0.5) * cell + j * ctx.atlas.size)
        rgb, alpha = ctx.atlas.colour(np.stack([x, y], -1))
        lum = cv.GaussianBlur(log(rgb).mean(-1).astype("f"), (0, 0), 1.2)
        good = ok & (ids > 0) & (alpha > 0.98)
        for axis in (0, 1):
            # Compare cells 5 apart, so both sides sit clear of the cut itself.
            s = lambda m, o: m[o : n - 5 + o] if axis == 0 else m[:, o : n - 5 + o]
            fine = s(good, 0) & s(good, 5)
            left, right = s(ids, 0)[fine], s(ids, 5)[fine]
            d = np.abs(s(lum, 5) - s(lum, 0))[fine]
            cut = left != right
            steps.append(d[cut])
            plain.append(d[~cut][::7])
            pairs.append(np.sort(np.stack([cams[left[cut] - 1], cams[right[cut] - 1]], 1), axis=1))
    steps, plain, pairs = np.concatenate(steps), np.concatenate(plain), np.concatenate(pairs)
    pct = lambda v: round(float(100 * np.expm1(np.median(v))), 2) if len(v) else None
    by = {}
    for a in range(len(CAMS)):
        for b in range(a, len(CAMS)):
            q = steps[(pairs[:, 0] == a) & (pairs[:, 1] == b)]
            if len(q) >= 200:
                by[f"{CAMS[a]}|{CAMS[b]}"] = dict(step_pct=pct(q), cells=len(q))
    return dict(step_pct=pct(steps), p90_pct=round(float(100 * np.expm1(np.percentile(steps, 90))), 2),
                within_photo_pct=pct(plain), cells=len(steps), by_camera=by)


def banding(ctx, step=0.1, half=5.5):
    """Atlas brightness in road coordinates: cross-road trench and along-road bands."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ctx.path_xy, axis=0), axis=1))]
    s = np.arange(0, d[-1], step)
    p = np.stack([np.interp(s, d, ctx.path_xy[:, k]) for k in (0, 1)], 1)
    q = np.stack([np.interp(s + 1.0, d, ctx.path_xy[:, k]) for k in (0, 1)], 1)
    o = np.stack([np.interp(s - 1.0, d, ctx.path_xy[:, k]) for k in (0, 1)], 1)
    tangent = (q - o) / np.maximum(np.linalg.norm(q - o, axis=1), 1e-6)[:, None]
    left = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    lat = np.arange(-half, half, step)
    rgb, alpha = ctx.atlas.colour(p[:, None] + lat[None, :, None] * left[:, None])
    lum = np.where(alpha > 0.98, log(rgb).mean(-1), np.nan)
    t = np.interp(s, d, ctx.path_t)

    def median(v, axis):
        some = np.isfinite(v).mean(axis) > 0.3
        with np.errstate(all="ignore"):
            return np.where(some, np.nanmedian(np.where(some[None] if axis == 0 else some[:, None], v, 0), axis), np.nan)

    centre = median(lum[:, np.abs(lat) < 0.9], 1)
    beside = median(lum[:, (np.abs(lat) > 1.4) & (np.abs(lat) < 2.8)], 1)
    trench = centre - beside
    # The same without lane markings: cells well above the road within 1 m to either side.
    level = np.stack([median(lum[:, np.abs(lat - x) < 1.0], 1) for x in lat], 1)
    bare = np.where(lum - level < 0.15, lum, np.nan)
    asphalt = median(bare[:, np.abs(lat) < 0.9], 1)
    sides = [asphalt - median(bare[:, (sign * lat > 2.0) & (sign * lat < 3.5)], 1) for sign in (1, -1)]
    # Bands: the across-road median after removing everything slower than about 12 m.
    line = median(lum[:, np.abs(lat) < 2.8], 1)
    ok = np.isfinite(line)
    fast = np.where(ok, line - smooth(line[None], ok[None], 4.0 / step)[0], np.nan)
    pct = lambda v: round(float(100 * v), 2) if np.isfinite(v) else None
    seconds = {}
    for a in np.arange(np.floor(t[0]), t[-1]):
        m = (t >= a) & (t < a + 1)
        mean = lambda v: pct(np.nanmean(v[m]) if np.isfinite(v[m]).any() else np.nan)
        seconds[f"{a:.0f}"] = dict(lane_left_pct=mean(sides[0]), lane_right_pct=mean(sides[1]),
                                   trench_pct=pct(np.nanmean(trench[m]) if np.isfinite(trench[m]).any() else np.nan),
                                   band_rms_pct=pct(np.sqrt(np.nanmean(fast[m] ** 2)) if np.isfinite(fast[m]).any() else np.nan))
    return dict(
        lane_left_abs_pct=pct(np.nanmean(np.abs(sides[0]))), lane_right_abs_pct=pct(np.nanmean(np.abs(sides[1]))),
        trench_mean_pct=pct(np.nanmean(trench)), trench_abs_pct=pct(np.nanmean(np.abs(trench))),
        band_rms_pct=pct(np.sqrt(np.nanmean(fast**2))), covered=float(np.isfinite(lum).mean()), by_second=seconds,
    )


def heights(ctx, times, splats=None):
    """Drawn mesh against each moment's fitted road plane, and against the ground splats it replaces."""
    rows = []
    for t in times:
        T = ctx.traj.T_world_ego(t)
        n, h = ctx.traj.ground_plane(t)
        nw = T[:3, :3] @ n
        x, y = np.meshgrid(np.arange(-15, 15.1, 1.0), np.arange(-5, 5.1, 1.0))
        xy = T[:2, 3] + np.stack([x, y], -1) @ T[:2, :2].T
        plane = -((xy - T[:2, 3]) @ nw[:2] + h) / nw[2] + T[2, 3]
        d = ctx.atlas.height(xy) - plane
        rows.append(np.c_[np.abs(x).ravel(), 100 * np.abs(d).ravel()])
    rows = np.concatenate(rows)
    rows = rows[np.isfinite(rows[:, 1])]
    out = {f"plane_cm_{a}_{b}m": round(float(np.median(rows[(rows[:, 0] >= a) & (rows[:, 0] < b), 1])), 2)
           for a, b in ((0, 5), (5, 10), (10, 15.5))}
    out["plane_cm_p95"] = round(float(np.percentile(rows[:, 1], 95)), 2)
    if splats is not None:
        g = splats.pts[(splats.pts[:, 24] == 0) & (splats.pts[:, 5] > 0.9)][::11]
        g = g[ctx.path.query(g[:, :2])[0] < 8]
        d = np.abs(ctx.atlas.height(g[:, :2]) - g[:, 2]) * 100
        d = d[np.isfinite(d)]
        out.update(splat_cm=round(float(np.median(d)), 2), splat_cm_p95=round(float(np.percentile(d, 95)), 2))
    return out


def pool(rows):
    """Pixel-weighted means of squares and of rates."""
    out = {}
    for name in REGIONS:
        q = [r["regions"][name] for r in rows if name in r["regions"]]
        if not q:
            continue
        w = np.array([e["pixels"] for e in q], float)
        e = dict(frames=len(q), coverage=round(float(np.average([v["coverage"] for v in q], weights=w)), 4),
                 clipped=round(float(np.average([v["clipped"] for v in q], weights=w)), 4))
        q = [v for v in q if "log_rms" in v]
        if q:
            w = np.array([v["pixels"] * v["coverage"] for v in q])
            for k in ("abs_code", "psnr", "extra_light", "missing_light"):
                e[k] = round(float(np.average([v[k] for v in q], weights=w)), 4)
            for k in ("log_rms", "lit_rms", "broad_rms", "detail_rms"):
                e[k] = round(float(np.sqrt(np.average([v[k] ** 2 for v in q], weights=w))), 4)
        out[name] = e
    return out


def run(args):
    if parse() is None:
        raise SystemExit("set RS_HOLDOUT to the value the scene was built with")
    used = {(o["cam"], o["n"]) for o in read(args.state / "observations.json")}
    ctx = Context(args.atlas, (640, 480))
    splats = Splats(args.scene, args.raster) if args.scene else None
    rows, marks = [], []
    for cam in CAMS:
        test, train = candidates(cam)
        leak = [r["n"] for r in test if (cam, r["n"]) in used]
        if leak:
            raise SystemExit(f"{cam}: {len(leak)} held-out frames are in the atlas; rebuild with RS_HOLDOUT")
        if not test or not train:
            raise SystemExit(f"{cam}: no held-out or no training frames with masks")
        field = light_field(ctx, cam, train[:: max(1, len(train) // 40)])
        for r in test:
            v = View(ctx, cam, r["n"], r["t"])
            regions, drawn = score(ctx, v, field, splats)
            rows.append(dict(cam=cam, n=r["n"], t=round(r["t"], 3), regions=regions))
            marks += [(cam, r["t"], cm, region) for cm, region in paint(ctx, v)]
            if args.panels:
                folder = args.out / "panels" / cam
                folder.mkdir(parents=True, exist_ok=True)
                diff = np.full(drawn.shape, 127.0)
                ok = drawn.any(-1)
                diff[ok] += (127 * np.clip(log(v.photo) - log(drawn), -1, 1))[ok]
                cv.imwrite(str(folder / f"{r['n']:06d}.jpg"), np.hstack([v.photo, drawn, diff]))
        print(cam, len(test), "held-out", json.dumps(pool([r for r in rows if r["cam"] == cam])), flush=True)

    def moved(q):
        if len(q) < 5:
            return dict(patches=len(q))
        cm = [m[2] for m in q]
        return dict(patches=len(q), median_cm=round(float(np.median(cm)), 2), p90_cm=round(float(np.percentile(cm, 90)), 2))

    doc = dict(
        holdout=parse(), frames=len(rows), objects=splats.objects if splats else 0, overall=pool(rows),
        cameras={c: pool([r for r in rows if r["cam"] == c]) for c in CAMS},
        paint={"all": moved(marks), **{c: moved([m for m in marks if m[0] == c]) for c in CAMS}},
        seams=seams(ctx, args.state), banding=banding(ctx),
        height=heights(ctx, sorted({r["t"] for r in rows}), splats),
        by_block={},
    )
    period, _, phase = parse()
    for b in sorted({int((r["t"] - phase) // period) for r in rows}):
        q = [r for r in rows if int((r["t"] - phase) // period) == b]
        doc["by_block"][f"{phase + b * period:.2f}"] = pool(q)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(doc, indent=1, allow_nan=False))
    (args.out / "frames.json").write_text(json.dumps(rows, allow_nan=False))
    print(json.dumps({k: doc[k] for k in ("overall", "paint", "seams", "height")}, indent=1))
    print("banding", {k: v for k, v in doc["banding"].items() if k != "by_second"})
    if getattr(args, "baseline", None):
        base = json.loads(Path(args.baseline).read_text())
        delta = baseline_delta(doc, base)
        (args.out / "baseline-delta.json").write_text(json.dumps(delta, indent=1))
        print("baseline", json.dumps(delta, indent=1))


def _num(doc, *keys):
    cur = doc
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur if isinstance(cur, (int, float)) else None


def baseline_delta(doc, base):
    """Same-machine deltas: this summary minus a baseline summary.json."""
    pairs = {
        "band_rms_pct": ("banding", "band_rms_pct"),
        "band_rms_t0_pct": ("banding", "by_second", "0", "band_rms_pct"),
        "seam_step_pct": ("seams", "step_pct"),
        "seam_p90_pct": ("seams", "p90_pct"),
        "paint_median_cm": ("paint", "all", "median_cm"),
        "paint_p90_cm": ("paint", "all", "p90_cm"),
        "paint_left_median_cm": ("paint", "left_repeater", "median_cm"),
        "road_path_psnr": ("overall", "road_path", "psnr"),
    }
    out = {}
    for name, path in pairs.items():
        now, before = _num(doc, *path), _num(base, *path)
        out[name] = dict(now=now, baseline=before, delta=None if now is None or before is None else round(now - before, 3))
    return out


if __name__ == "__main__":
    require_render_host()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atlas", type=Path, default=Path("work/run/atlas"), help="folder with ground.json")
    p.add_argument("--state", type=Path, default=Path("work/run/atlas-state"), help="GT_WORK of that atlas")
    p.add_argument("--scene", type=Path, help="folder with map.json: also draw its splats")
    p.add_argument("--raster", type=Path, default=Path("maps/object-v3/raster.dylib"),
                   help="built from pipeline/livemap/raster.cpp")
    p.add_argument("--panels", action="store_true", help="write photo | drawn | difference images (private)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="summary.json from the same machine, usually a main build")
    run(p.parse_args())
