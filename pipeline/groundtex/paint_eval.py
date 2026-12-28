"""Measure how straight the atlas draws lane paint. Numbers only.

    python -m pipeline.groundtex.paint_eval --atlas work/run/atlas --state work/run/atlas-state [--heldout 2.5:0.5:2.25]

Lines are traced in the finished textures, not with the matcher that aligned them:
  jump     sideways step of a line where the source photograph changes
  smear    5-95% spread of the line's centre about a smooth curve over 4 m: how wide a ghost its zigzag draws
  double   share of traced paint with a second line 8-50 cm beside it
`shapes` compares successive photographs of one camera on arrows, letters and dash ends, along and across the road.
With --heldout (period:length:phase, a build that left those photographs out), each such photograph is compared with
the atlas on paint: `raw` where the uncorrected poses and rig put it, `placed` where the paint fit of the *other*
photographs predicts it, `shape` after removing one x, y, heading fit from it.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from pipeline.common.cams import CAMS
from pipeline.common.render_target import require_render_host
from pipeline.groundtex import atlas, paint

STEP, FINE = 0.04, 0.02  # metres along and across the road
HALF = 8.0


class Drawn:
    def __init__(self, folder, state):
        self.folder, self.state = Path(folder), Path(state)
        doc = json.loads((self.folder / "ground.json").read_text())
        self.tiles = {tuple(map(int, t["id"].split("_"))): t for t in doc["tiles"]}
        self.cache = {}

    def tile(self, k):
        if k not in self.cache:
            t = self.tiles[k]
            g, n = t["gutter"], t["pixels"]
            im = np.asarray(Image.open(self.folder / t["texture"]).convert("RGBA"))[g : g + n, g : g + n]
            im = cv.resize(im, (512, 512), interpolation=cv.INTER_AREA)
            self.cache[k] = im, np.load(self.state / "state" / f"{k[0]}_{k[1]}.npy")["id"]
        return self.cache[k]

    def sample(self, xy):
        """RGB, opacity and source photograph at world points."""
        shape = xy.shape[:-1]
        xy = xy.reshape(-1, 2)
        key = np.floor(xy / atlas.M).astype(int)
        rgba, ids = np.zeros((len(xy), 4), "B"), np.zeros(len(xy), int)
        for k in map(tuple, np.unique(key, axis=0)):
            if k in self.tiles:
                s = np.flatnonzero((key == k).all(1))
                im, source = self.tile(k)
                q = xy[s] / atlas.M - k
                rgba[s] = im[tuple((q[:, ::-1] * 512).astype(int).clip(0, 511).T)]
                ids[s] = source[tuple((q[:, ::-1] * atlas.N).astype(int).clip(0, atlas.N - 1).T)]
        return rgba.reshape(shape + (4,)), ids.reshape(shape)


def road_strip(drawn, tr):
    """The atlas unrolled along the driven line: rows are stations, columns run from right to left."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tr.p[:, :2], axis=0), axis=1))]
    s = np.arange(0, d[-1], STEP)
    at = lambda v: np.stack([np.interp(v, d, tr.p[:, k]) for k in (0, 1)], 1)
    g = at(s + 2) - at(s - 2)
    g /= np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
    lat = np.arange(-HALF, HALF, FINE)
    rgba, ids = drawn.sample(at(s)[:, None] + lat[None, :, None] * np.stack([-g[:, 1], g[:, 0]], 1)[:, None])
    return rgba, ids, lat, np.interp(s, d, tr.t)


def ridges(rgba, lat):
    """Per station: centres (m) of bright marks 5-40 cm wide with a dark road on both sides."""
    v = np.log(rgba[:, :, :3].astype("f").mean(2) + 4)
    ok = rgba[:, :, 3] > 250
    n = round(0.6 / FINE) | 1
    top = v - cv.morphologyEx(v, cv.MORPH_OPEN, np.ones((1, n), "B"))
    top[cv.erode(ok.astype("B"), np.ones((1, n), "B")) == 0] = 0
    out = []
    for row in top:
        on = np.r_[0, row > 0.35, 0].astype(int)
        lo, hi = np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)
        keep = (hi - lo) * FINE
        out.append([(float(np.average(lat[a:b], weights=row[a:b])), a) for a, b, w in zip(lo, hi, keep) if 0.05 <= w <= 0.4])
    return out


def trace(marks, gap=0.25, limit=0.4):
    """Follow marks from station to station. Each track is (station, centre) pairs."""
    live, done = [], []
    for i, row in enumerate(marks):
        free = [m[0] for m in row]
        keep = []
        for k in sorted(live, key=lambda k: -len(k)):
            c = min(free, key=lambda y: abs(y - k[-1][1]), default=None)
            if c is not None and abs(c - k[-1][1]) < limit:
                k.append((i, c))
                free.remove(c)
                keep.append(k)
            elif (i - k[-1][0]) * STEP > gap:
                done.append(k)
            else:
                keep.append(k)
        live = keep + [[(i, y)] for y in free]
    # Grass and gravel give short, broken tracks; a dash is about 3 m long.
    return [np.array(k) for k in done + live if len(k) * STEP > 1.6 and len(k) > 0.85 * (k[-1][0] - k[0][0])]


def lines(drawn, tr):
    rgba, ids, lat, times = road_strip(drawn, tr)
    marks = ridges(rgba, lat)
    column = lambda y: np.clip(((y - lat[0]) / FINE).round().astype(int), 0, len(lat) - 1)
    jumps, when, beside, smear, length, twin = [], [], [], [], [], []
    for k in trace(marks):
        st, y = k[:, 0].astype(int), k[:, 1]
        if abs(np.polyfit(st * STEP, y, 1)[0]) > 0.5:
            continue
        twin += [min((abs(c - q[0]) for q in marks[i] if q[0] != c), default=9) for i, c in zip(st, y)]
        length.append((st[-1] - st[0]) * STEP)
        src = ids[st, column(y)]
        cuts = np.flatnonzero(np.diff(src) != 0) + 1
        edge = np.r_[0, cuts, len(st)]
        runs = [(a, b) for a, b in zip(edge[:-1], edge[1:]) if b - a >= 5]  # ignore slivers under 20 cm
        for (a, b), (c, e) in zip(runs[:-1], runs[1:]):
            if st[c] - st[b - 1] > 12:
                continue
            mid = (st[b - 1] + st[c]) / 2
            ends = []
            for u in (np.arange(max(a, b - 25), b), np.arange(c, min(e, c + 25))):
                fit = np.polyfit(st[u] - mid, y[u], 1) if len(u) >= 12 else [0, np.median(y[u])]
                ends.append(fit[1])
            jumps.append(abs(ends[1] - ends[0]) * 100)
            when.append(times[int(mid)])
            beside.append(abs(y[c]))
        for a in range(st[0], st[-1] - 99, 50):
            m = (st >= a) & (st < a + 100)
            if m.sum() > 60:
                r = y[m] - np.polyval(np.polyfit(st[m] - a, y[m], 2), st[m] - a)
                smear.append(np.ptp(np.percentile(r, [5, 95])) * 100)
    twin, beside = np.array(twin), np.array(beside)
    jumps, when = np.array(jumps), np.array(when)
    pct = lambda v, q: round(float(np.percentile(v, q)), 2) if len(v) else None
    each = {f"{t:.0f}": dict(cuts=int(m.sum()), median=pct(jumps[m], 50), p90=pct(jumps[m], 90))
            for t in np.arange(np.floor(times[0]), times[-1]) for m in [(when >= t) & (when < t + 1)] if m.any()}
    return dict(
        cuts=len(jumps), jump_cm=dict(median=pct(jumps, 50), p90=pct(jumps, 90), over_10cm=round(float((jumps > 10).mean()), 3)),
        **{f"jump_cm_{n}": dict(cuts=int(m.sum()), median=pct(jumps[m], 50), p90=pct(jumps[m], 90))
           for n, m in (("within_4m", beside < 4), ("beyond_4m", beside >= 4))},
        smear_cm=dict(median=pct(smear, 50), p90=pct(smear, 90)), double=round(float(np.mean((twin > 0.08) & (twin < 0.5))), 4),
        traced_m=round(float(sum(length)), 1), by_second=each,
    )


def shapes(drawn):
    """Disagreement of successive photographs of one camera on arrows, letters and dash ends, along and across the road."""
    tr, _, _ = atlas.inputs()
    rows = json.loads((drawn.state / "observations.json").read_text())

    def seen(r):
        box, rgb, q = atlas.coarse(r)[:3]
        return box, paint.markings(rgb, q > 0), q > 0

    with ThreadPoolExecutor(3) as ex:
        chunks = list(ex.map(seen, rows))
    got = {"front": [], "others": []}
    for a, x in zip(rows, chunks):
        ahead = tr.T_world_ego(a["t"])[:2, 0]
        ahead = ahead / np.linalg.norm(ahead)
        for b, y in zip(rows, chunks):
            if a["cam"] == b["cam"] and 0 < a["t"] - b["t"] < 0.3:
                m = paint.compare(x, y)
                w = np.linalg.eigvalsh(m[:, 4:8].reshape(-1, 2, 2))
                d = m[(w[:, 0] > 0.05 * w[:, 1]) & (m[:, 8] > 0.7), 2:4]
                got["front" if a["cam"] == "front" else "others"].extend(np.c_[d @ ahead, d @ [-ahead[1], ahead[0]]])
    cm = lambda v: [round(float(q), 2) for q in np.percentile(np.abs(v) * 100, [50, 90])]
    return {k: dict(patches=len(v), along_cm=cm(np.array(v)[:, 0]), across_cm=cm(np.array(v)[:, 1])) for k, v in got.items() if len(v) >= 10}


def heldout(drawn, spec):
    """Paint displacement between the atlas and photographs it never used."""
    period, span, phase = map(float, spec.split(":"))
    tr, rig, _ = atlas.inputs()
    used = {(r["cam"], r["n"]) for r in json.loads((drawn.state / "observations.json").read_text())}
    rows, last = [], {}
    for cam in CAMS:
        for e in atlas.table(cam):
            block = (e["t"] - phase) % period < span and tr.t[0] <= e["t"] <= tr.t[-1]
            if block and e["n"] in atlas.files(cam, "road") and e["t"] - last.get(cam, -9) > 0.07:
                assert (cam, e["n"]) not in used, "this atlas used a held-out photograph"
                last[cam] = e["t"]
                rows.append(dict(cam=cam, n=e["n"], t=e["t"]))
    fit = drawn.state / "paint.json"
    fit = json.loads(fit.read_text()) if fit.exists() else {}
    out = {c: dict(raw=[], placed=[], shape=[]) for c in CAMS}

    def against(r):
        box, rgb, q = atlas.coarse(r)[:3]
        x, y = np.meshgrid(np.arange(box[2]) + box[0] + 0.5, np.arange(box[3]) + box[1] + 0.5)
        rgba, _ = drawn.sample(np.stack([x, y], -1) * atlas.C)
        solid = rgba[:, :, 3] > 250
        m = paint.compare((box, paint.markings(rgb, q > 0), q > 0),
                          (box, paint.markings(rgba[:, :, 2::-1].copy(), solid), solid))
        axis = np.linalg.eigh(m[:, 4:8].reshape(-1, 2, 2))[1][:, :, 1]
        return m[:, :2], axis, np.einsum("ni,ni->n", axis, m[:, 2:4])

    for r in rows:
        xy, axis, e = against(r)
        got = out[r["cam"]]
        got["raw"].extend(np.abs(e) * 100)
        if "car" in fit:
            got["placed"].extend(np.abs(against(dict(r, paint=paint.predicted(fit, CAMS, r["cam"], r["t"])))[2]) * 100)
        if len(e) >= 6:
            G = np.einsum("ni,nij->nj", axis, paint.basis(tr, rig[r["cam"]], r["t"], xy))[:, :3] * [1, 1, 10]
            z, w = np.zeros(3), np.ones(len(e))
            for _ in range(20):
                z = np.linalg.solve(G.T @ (w[:, None] * G) + 1e-3 * np.eye(3), G.T @ (w * e))
                w = 1 / (1 + ((e - G @ z) / 0.05) ** 2)
            got["shape"].extend(np.abs(e - G @ z) * 100)

    def pct(v):
        if len(v) < 10:
            return dict(patches=len(v))
        return dict(patches=len(v), median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2))

    return dict(photographs=len(rows), all={k: pct(sum((v[k] for v in out.values()), [])) for k in ("raw", "placed", "shape")},
                cameras={c: {k: pct(q) for k, q in v.items()} for c, v in out.items()})


if __name__ == "__main__":
    require_render_host()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atlas", type=Path, default=Path("work/run/atlas"))
    p.add_argument("--state", type=Path, default=Path("work/run/atlas-state"))
    p.add_argument("--heldout")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    drawn = Drawn(a.atlas, a.state)
    doc = dict(lines=lines(drawn, atlas.inputs()[0]), shapes=shapes(drawn))
    if a.heldout:
        doc["heldout"] = heldout(drawn, a.heldout)
    text = json.dumps(doc, indent=1)
    if a.out:
        a.out.write_text(text)
    print(text)
