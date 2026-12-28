"""Frozen-rig metric holdout. Only the delivered camera parameters/masks cross drives."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from raw import write
from stages import HOME, binlink, read

sys.path.insert(0, str(HOME / "pipeline/calib"))
import short
from deliver import bundle, transfers
from evidence import misfit, score
from features import CAMS, W, extract, match
from ground import measure
from solve import B, Scene


class SparseEvidence(ValueError):
    pass


def samples():
    tl = np.load("data/drive/timeline.npz")
    rows = [read(f"data/drive/cams/{c}.json") for c in CAMS]
    times = [np.array([e["t"] for e in rr]) for rr in rows]
    dt = tl["t"]
    xy = np.c_[tl["x"], tl["y"]]
    ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    # Pick straight, forward-moving support by odometer, not a benchmark timestamp.
    cand = []
    for lo, hi in read("inventory.json")["moving"]:
        for a in range(int(np.searchsorted(dt, lo)), int(np.searchsorted(dt, hi)), 9):
            b = np.searchsorted(ds, ds[a] + 16)
            if b < len(dt) and dt[b] <= hi and np.min(tl["speed"][a : b + 1]) > 0.5:
                cand.append((np.ptp(tl["yaw"][a : b + 1]), a, b))
    if not cand:
        raise SparseEvidence(
            "not enough forward motion for a 16 m independent rig scale check"
        )
    _, a, b = min(cand)
    holds = [(a, b)]
    # Reserve panels using telemetry alone, before computing visual residuals.
    for _ in range(2):
        possible = [
            (yaw, i, j)
            for yaw, i, j in cand
            if yaw <= np.deg2rad(6)
            and all(dt[j] < dt[l] - 0.4 or dt[i] > dt[h] + 0.4 for l, h in holds)
        ]
        if not possible:
            break
        _, i, j = max(
            possible,
            key=lambda r: (min(abs(ds[r[1]] - ds[l]) for l, _ in holds), -r[0]),
        )
        holds.append((i, j))
    train = []
    for lo, hi in read("inventory.json")["moving"]:
        for i in range(np.searchsorted(dt, lo), np.searchsorted(dt, hi), 12):
            j = np.searchsorted(ds, ds[i] + 13)
            if (
                j >= len(dt)
                or dt[j] > hi
                or any(dt[j] >= dt[l] - 0.4 and dt[i] <= dt[h] + 0.4 for l, h in holds)
            ):
                continue
            train.append((float(np.ptp(tl["yaw"][i : j + 1])), i, j))
    selected = []
    for _, i, j in sorted(train, reverse=True):
        if all(j < l or i > h for l, h in selected):
            selected.append((i, j))
        if len(selected) == 5:
            break

    def make(i, j, seg):
        out = []
        for k in np.unique(np.searchsorted(ds, np.linspace(ds[i], ds[j], 18))):
            t = dt[k]
            ids = [int(np.argmin(abs(tt - t))) for tt in times]
            delta = [float(tt[u] - t) for tt, u in zip(times, ids)]
            if max(map(abs, delta)) > 0.021:
                continue
            out.append(
                dict(
                    t=float(t),
                    xy=xy[k].tolist(),
                    yaw=float(tl["yaw"][k]),
                    seg=seg,
                    ns=[rr[u]["n"] for rr, u in zip(rows, ids)],
                    dt=delta,
                )
            )
        return out

    hh = [make(*hold, 5) for hold in holds]
    if any(len(panel) < 10 for panel in hh):
        raise SparseEvidence(
            "not enough synchronized six-camera shutters to verify the rig"
        )
    return hh, [r for s, (i, j) in enumerate(sorted(selected)) for r in make(i, j, s)]


def prepare(fr):
    # Feature caches are indexed by position in frames.json. Never reuse with new frames.
    for d in ("features", "matches", "matches-split"):
        if (W / d).exists():
            shutil.rmtree(W / d)
    (W / "features").mkdir(parents=True)
    write(W / "frames.json", fr)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                extract,
                [(k, c, n) for k, f in enumerate(fr) for c, n in enumerate(f["ns"])],
            )
        )
    match(fr)


def frozen(spec, step):
    # Same blind BA sequence as calib/scale.py, expressed directly in delivered ego
    # coordinates. That script's final align(Scene().load()) would load the old drive.
    s = Scene("scale")
    s.w = W / f"blind-{step}"
    s.w.mkdir(exist_ok=True)
    ix = np.flatnonzero(s.valid)
    ts = np.array([s.fr[k]["t"] for k in ix])
    s.base[:] = 0
    s.base[ix, 0] = step * np.arange(len(ix))
    for c, n in enumerate(CAMS):
        q = spec[n]
        T = np.asarray(q["T_ego_cam"])
        s.cam[c] = np.r_[
            q["params"],
            Rot.from_matrix(B[c].T @ T[:3, :3]).as_rotvec(),
            T[:3, 3],
            q["time_offset_s"],
            q["rs_readout_s"],
        ]
    fixed = s.cam.copy()

    def velocities():
        pp = s.base[ix, :2] + s.dtfr[ix, 3:5]
        s.base[ix, 3:5] = np.gradient(pp, ts, axis=0)
        s.base[ix, 5] = np.gradient(s.base[ix, 2] + s.dtfr[ix, 2], ts)

    velocities()
    s.initialize(s.tracks(True), 7, 24)
    s.ba(55, 3, 2)
    velocities()
    s.initialize(s.tracks(True), 12, 12)
    s.ba(45, 2.5, 2)
    s.prune(4)
    velocities()
    s.ba(35, 1.7, 2)
    if not np.allclose(fixed, s.cam, rtol=1e-8, atol=1e-8):
        raise RuntimeError("metric check changed fixed camera parameters")
    x = np.pad(s.base[ix, :2], ((0, 0), (0, 1))) + s.dtfr[ix, 3:]
    dist = np.linalg.norm(np.diff(x, axis=0), axis=1).sum()
    tar, _, uv = transfers(s)
    err = np.linalg.norm(s.pixels[tar] - uv, axis=1)
    per = {}
    target_rows = {}
    spatial = {}
    for i, n in enumerate(CAMS):
        sel = tar // 3100 % 6 == i
        # One residual per target image feature even if several other lenses
        # independently triangulated it. Windows have disjoint target shutters.
        unique, ix, multiplicity = np.unique(
            tar[sel], return_inverse=True, return_counts=True
        )
        es = err[sel][np.argsort(ix, kind="stable")]
        target_rows[n] = [
            (int(s.fr[k // 3100 // 6]["ns"][i]), int(k % 3100)) for k in unique
        ]
        if len(unique):
            uvp = s.pixels[unique]
            size = np.array([spec[n]["width"], spec[n]["height"]])
            frac = uvp / size
            spatial[n] = dict(
                native_size=size.tolist(),
                uv_p10_p50_p90=np.round(
                    np.percentile(uvp, [10, 50, 90], axis=0), 1
                ).tolist(),
                left_middle_right=np.bincount(
                    np.clip((frac[:, 0] * 3).astype(int), 0, 2), minlength=3
                ).tolist(),
            )
        per[n] = (
            [float(np.median(v)) for v in np.split(es, np.cumsum(multiplicity)[:-1])]
            if len(unique)
            else []
        )
    tl = np.load("data/drive/timeline.npz")
    sel = (tl["t"] >= ts[0]) & (tl["t"] <= ts[-1])
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    telem = integrate(tl["speed"][sel], tl["t"][sel])
    return dict(
        start_spacing_m=step,
        interval_s=[float(ts[0]), float(ts[-1])],
        distance_m=float(dist),
        telemetry_m=float(telem),
        transfer=per,
        target_rows=target_rows,
        spatial=spatial,
        speed_mean=float(np.mean(tl["speed"][sel])),
        yaw_rate_deg_s_p50=float(
            np.median(np.rad2deg(np.gradient(np.unwrap(tl["yaw"]), tl["t"]))[sel])
        ),
    )


def check(spec, panels, matched=None):
    # Equal lens votes, not feature-count votes: the wide rear lens can contribute
    # hundreds of times more correspondences than the front. Normalize to 1448 px.
    combined = [{c: [] for c in CAMS} for _ in range(2)]
    checks = []
    warnings = []
    for panel in panels:
        prepare(panel)
        runs = []
        for i, step in enumerate((0.6, 1.3)):
            try:
                r = frozen(spec, step)
            except (ValueError, IndexError, np.linalg.LinAlgError, cv.error) as e:
                warnings.append(
                    f"{panel[0]['t']:.2f}s, spacing {step}: insufficient visual support ({e})"
                )
                continue
            ids = r.pop("target_rows")
            for c, es in r["transfer"].items():
                combined[i][c].extend(es)
                med = float(np.median(es)) if es else None
                if matched is not None:
                    matched[i][c].update(zip(ids[c], es))
                r["transfer"][c] = dict(count=len(es), median_px=med)
                if med is not None and med > (5 if c == "front" else 3):
                    warnings.append(
                        f"{c} {r['interval_s'][0]:.2f}–{r['interval_s'][1]:.2f}s: {med:.2f} native px on {len(es)} targets (spacing {step} m)"
                    )
            if abs(r["distance_m"] / r["telemetry_m"] - 1) > 0.05:
                warnings.append(
                    f"{r['interval_s'][0]:.2f}s: visual scale differs from telemetry by over 5%"
                )
            runs.append(r)
        checks.append(runs)
    pools = []
    counts = {}
    lens = {}
    support = {}
    for bucket in combined:
        pools.append(
            {
                c: dict(count=len(es), median_px=float(np.median(es)) if es else None)
                for c, es in bucket.items()
            }
        )
    for c in CAMS:
        counts[c] = min(p[c]["count"] for p in pools)
        support[c] = sum(
            len(rs) == 2 and all(r["transfer"][c]["count"] >= 5 for r in rs)
            for rs in checks
        )
        if counts[c] >= 10 and support[c] >= 2:
            lens[c] = (
                float(np.median([p[c]["median_px"] for p in pools]))
                * 1448
                / spec[c]["width"]
            )
        else:
            warnings.append(
                f"{c}: sparse visual support, {counts[c]} targets, {support[c]} supported panels; not a mismatch verdict"
            )
    return dict(
        panels=checks,
        pooled_transfers=pools,
        counts=counts,
        supported_panels=support,
        lens_px=lens,
        pooled_px=float(np.median(list(lens.values()))) if len(lens) >= 4 else None,
        warnings=warnings,
    )


BASELINE = Path(__file__).with_name("rig-baseline.json")


def rig_hash():
    return hashlib.sha256((HOME / "calib/rig.json").read_bytes()).hexdigest()


def fresh_bundle():
    """True when the installed rig was solved from a drive, not the reference bundle."""
    stored = HOME / "calib/rig.json"
    if not stored.is_file():
        return False
    digest = rig_hash()
    origin = HOME / "calib/origin.json"
    if origin.is_file():
        doc = read(origin)
        if doc.get("source") == "fresh" and doc.get("rig_sha256") == digest:
            return True
    receipt = W / "verification.json"
    local = Path("calib/rig.json")
    if receipt.is_file() and local.is_file():
        doc = read(receipt)
        if doc.get("mode") == "fresh" or doc.get("selected") == "fresh":
            return hashlib.sha256(local.read_bytes()).hexdigest() == digest
    return False


def keep_fresh_bundle(saved):
    """Reuse a drive-local solve without the stored-bundle empirical gate."""
    masks = HOME / "calib/masks"
    if not masks.is_dir():
        raise FileNotFoundError(masks)
    W.mkdir(parents=True, exist_ok=True)
    shutil.copytree(masks, "calib/masks", dirs_exist_ok=True)
    write(
        W / "verification.json",
        dict(
            mode="fresh",
            selected="fresh",
            warnings=["drive-local rig retained; stored-bundle baseline does not apply"],
        ),
    )
    write("calib/rig.json", saved)
    print("selected fresh", flush=True)


def baseline():
    from drive import heavy
    from transactions import atomic_json, identity, lock

    # Disjoint from the original rig solve, its scale test and the requested proof.
    windows = [(115, 145), (161, 191), (329, 359)]
    rows = []
    with lock(
        HOME / "work/locks/reconstruction.lock",
        True,
        identity(),
        drive="stored-rig-reference",
        stage="baseline",
    ):
        for a, b in windows:
            while heavy():
                time.sleep(10)
            with tempfile.TemporaryDirectory(
                dir=HOME / "work", prefix="rig-reference-"
            ) as td:
                root = Path(td)
                (root / "data").mkdir()
                (root / "data/drive").symlink_to(HOME / "data/drive")
                (root / "calib").mkdir()
                (root / "calib/masks").symlink_to(HOME / "calib/masks")
                write(root / "inventory.json", dict(moving=[[a, b]]))
                subprocess.run(
                    [sys.executable, __file__, "reference-panel"],
                    cwd=root,
                    env=dict(os.environ, RS=str(root), PYTHONPATH=str(HOME)),
                    check=True,
                )
                m = read(root / "measure.json")
                rows.append(
                    dict(
                        window=[a, b],
                        pooled_px=m["pooled_px"],
                        lens_px=m["lens_px"],
                        counts=m["counts"],
                        supported_panels=m["supported_panels"],
                        panel_ranges=[r[0]["interval_s"] for r in m["panels"] if r],
                    )
                )
                print("baseline", rows[-1], flush=True)

    def limit(xs):
        x = np.asarray(xs)
        return round(
            float(
                max(
                    3 * x.max(), x.max() + 6 * 1.4826 * np.median(abs(x - np.median(x)))
                )
            ),
            4,
        )

    if any(r["pooled_px"] is None for r in rows):
        raise ValueError("reference missing gross-pooled evidence")
    per = {
        c: limit([r["lens_px"][c] for r in rows if c in r["lens_px"]])
        for c in CAMS
        if sum(c in r["lens_px"] for r in rows) >= 2
    }
    atomic_json(
        BASELINE,
        dict(
            rig_sha256=rig_hash(),
            reference="calibrated HW4 drive, native exposures and telemetry only",
            normalization="1448 px image width; median per lens over disjoint shutters, median across two starts, median across lenses",
            rule="max(3 * worst reference, worst reference + 6 * scaled MAD)",
            windows=rows,
            limit_px=limit([r["pooled_px"] for r in rows]),
            lens_limits=per,
        ),
    )


def gross(r, base, spec):
    why = []
    if r["pooled_px"] is not None and r["pooled_px"] > base["limit_px"]:
        why.append(f"pooled {r['pooled_px']:.2f} > {base['limit_px']:.2f} px")
    for c, v in r["lens_px"].items():
        lim = base["lens_limits"].get(c)
        if lim is None or v <= lim:
            continue
        # One bad panel is never a hardware veto. Confirm the pooled lens change
        # independently on at least two panels, at both starting spacings.
        n = sum(
            len(rs) == 2
            and all(
                x["transfer"][c]["count"] >= 5
                and x["transfer"][c]["median_px"] * 1448 / spec[c]["width"] > lim
                for x in rs
            )
            for rs in r["panels"]
        )
        if n >= 2:
            why.append(
                f"{c} pooled {v:.2f} > {lim:.2f} px, independently confirmed on {n} panels"
            )
    return why


def paired(a, b, spec):
    results = []
    for i in range(2):
        scores = {}
        for c in CAMS:
            x, y = a[i][c], b[i][c]
            common = sorted(x.keys() & y.keys())
            count = len(common)
            if count < 50 or count < 0.8 * len(x):
                return False, results
            fac = 1448 / spec[c]["width"]
            scores[c] = [float(np.median([p[k] for k in common])) * fac for p in (x, y)]
        results.append(scores)
    passed = all(
        np.median([p[1] for p in s.values()])
        < 0.95 * np.median([p[0] for p in s.values()])
        and all(y <= 1.1 * x for x, y in s.values())
        for s in results
    )
    return bool(passed), results


def candidate(old, train):
    prepare(sorted(train, key=lambda r: r["t"]))
    s = Scene()
    s.run()
    measure(s)
    fitted = bundle(s)
    new = {}
    for i, c in enumerate(CAMS):
        T = np.eye(4)
        T[:3, :3] = fitted["R"][i]
        T[:3, 3] = fitted["pos"][i]
        p = s.cam[i]
        ref = np.array(old[c]["T_ego_cam"])
        if (
            np.linalg.norm(T[:3, 3] - ref[:3, 3]) > 0.25
            or Rot.from_matrix(ref[:3, :3].T @ T[:3, :3]).magnitude() > np.deg2rad(5)
            or max(abs(p[:2] / old[c]["params"][:2] - 1)) > 0.1
        ):
            raise ValueError(f"{c}: implausible refit displacement or focal length")
        new[c] = dict(
            old[c],
            T_ego_cam=T.tolist(),
            params=p[:8].tolist(),
            time_offset_s=float(p[14]),
            rs_readout_s=float(p[15]),
        )
    return new


def target_map():
    return [{c: {} for c in CAMS} for _ in range(2)]


def solve_fresh():
    """Solve a drive-local rig when the installation has no stored bundle."""
    W.mkdir(parents=True, exist_ok=True)
    binlink(HOME / "work/calib/build/rig_ba", W / "build/rig_ba")
    env = dict(os.environ, RS=str(Path.cwd()), PYTHONPATH=str(HOME), BA_THREADS=os.environ.get("BA_THREADS", "4"))
    py = sys.executable
    scripts = [
        [py, "-u", str(HOME / "pipeline/calib/features.py")],
        [py, "-u", str(HOME / "pipeline/calib/solve.py"), "all"],
        [py, "-u", str(HOME / "pipeline/calib/solve.py"), "A"],
        [py, "-u", str(HOME / "pipeline/calib/solve.py"), "B"],
        [py, "-u", str(HOME / "pipeline/calib/ground.py")],
        [py, "-u", str(HOME / "pipeline/calib/scale.py")],
        [py, "-u", str(HOME / "pipeline/calib/deliver.py")],
    ]
    for cmd in scripts:
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)
    dest = HOME / "calib"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2("calib/rig.json", dest / "rig.json")
    shutil.copytree("calib/masks", dest / "masks", dirs_exist_ok=True)
    write(
        dest / "origin.json",
        dict(
            source="fresh",
            rig_sha256=hashlib.sha256((dest / "rig.json").read_bytes()).hexdigest(),
        ),
    )
    write(
        W / "verification.json",
        dict(mode="fresh", selected="fresh", warnings=["no stored rig; solved from this drive"]),
    )
    print("selected fresh", flush=True)


def fallbacks(sizes):
    """Rigs to use when the drive cannot calibrate itself, best first."""
    path = HOME / "calib/rig.json"
    if path.is_file() and (HOME / "calib/masks").is_dir():
        saved = read(path)
        size = {c: [q["width"], q["height"]] for c, q in saved["cameras"].items()}
        if size == sizes:
            yield "installed", saved
    yield "nominal", dict(source="nominal HW3 prior, not measured on this car", cameras=short.nominal(sizes))


def self_calibrate():
    """Calibrate this drive from its own clips; otherwise use the best rig that its frames do not contradict."""
    if len(CAMS) != 4:
        raise ValueError("--rig calibrate is for the four-camera set; use --rig refit with six cameras")
    sizes = read("data/drive/meta.json")["sizes"]
    W.mkdir(parents=True, exist_ok=True)
    binlink(HOME / "work/calib/build/rig_ba", W / "build/rig_ba")
    cameras, measured = short.calibrate()
    report = dict(mode="calibrate", selected=None, warnings=[], calibration=measured)
    table = measured.get("table", [])
    if cameras:
        rig = dict(source="short-drive self-calibration", cameras=cameras)
        low = [f"{c}: {q['why']}" for c, q in measured["confidence"].items() if q["level"] == "low"]
        report.update(selected="calibrated", warnings=low)
        report["message"] = ["Calibrated the four cameras from this drive.", *table, *("WARNING: " + w for w in low)]
    else:
        report["warnings"].append("not calibrated from this drive: " + measured["reason"])
        report["fallback_check"] = checks = {}
        for name, rig in fallbacks(sizes):
            if measured.get("frames"):
                try:
                    checks[name] = held = score(rig["cameras"])
                except short.SOLVER_ERRORS:
                    bad = "it cannot reproduce the held-out road"
                else:
                    bad = misfit(held)
                if bad:
                    report["warnings"].append(f"{name} rig does not fit this drive: {bad}")
                    continue
            else:
                report["warnings"].append(f"{name} rig is unchecked: the drive has too little evidence to test it")
            report["selected"] = name
            break
        text = {
            "installed": "Using the installed rig instead.",
            "nominal": "Using the nominal HW3 rig instead. It is a guess, not a measurement of this car: expect "
            "misaligned cameras, and calibrate from a longer drive with turns before trusting the scene.",
            None: "No usable rig: record a longer drive with turns, or use --rig stored if you trust the installed rig.",
        }[report["selected"]]
        report["message"] = ["WARNING: " + w for w in report["warnings"]] + [text, *table]
    write(W / "verification.json", report)
    if report["selected"] is None:
        raise ValueError("; ".join([*report["warnings"], text]))
    if report["selected"] == "installed":
        shutil.copytree(HOME / "calib/masks", "calib/masks", dirs_exist_ok=True)
    else:
        short.masks()
    write("calib/rig.json", rig)
    print("\n".join(report["message"]), flush=True)


def run():
    mode = os.environ.get("RUN_RIG", "verify")
    if mode == "calibrate":
        return self_calibrate()
    stored = HOME / "calib/rig.json"
    if not stored.is_file():
        solve_fresh()
        return
    saved = read(stored)
    old = saved["cameras"]
    meta = read("data/drive/meta.json")
    if set(meta["cams"]) != set(old) or any(
        meta["sizes"][c] != [q["width"], q["height"]] for c, q in old.items()
    ):
        raise ValueError("incompatible camera roster or native resolution")
    W.mkdir(parents=True, exist_ok=True)
    shutil.copytree(HOME / "calib/masks", "calib/masks", dirs_exist_ok=True)
    report = dict(mode=mode, selected="stored", warnings=[])
    file = W / "verification.json"
    if mode != "stored":
        base = read(BASELINE)
        if base["rig_sha256"] != rig_hash():
            # A clean clone writes the drive-local solve into calib/. Default
            # --rig verify must keep that bundle instead of demanding the
            # reference-car baseline hash.
            if fresh_bundle():
                keep_fresh_bundle(saved)
                return
            raise ValueError(
                "empirical baseline belongs to a different stored bundle; rebuild baseline"
            )
        binlink(HOME / "work/calib/build/rig_ba", W / "build/rig_ba")
        held = target_map()
        try:
            hh, train = samples()
        except SparseEvidence as e:
            hh = []
            train = []
            report["warnings"].append(str(e))
        r = check(old, hh, held if mode == "refit" else None)
        report.update(measurements=r, baseline=base)
        report["warnings"] += r["warnings"]
        bad = gross(r, base, old)
        if bad:
            report.update(selected=None, gross_mismatch=bad)
            write(file, report)
            raise ValueError("incompatible rig: " + "; ".join(bad))
        if mode == "refit":
            duration = sum(b - a for a, b in read("inventory.json")["moving"])
            turns = sum(
                np.ptp(np.unwrap([r["yaw"] for r in train if r["seg"] == i]))
                >= np.deg2rad(12)
                for i in {r["seg"] for r in train}
            )
            small = min(r["counts"].values())
            report["refit_evidence"] = dict(
                moving_seconds=duration,
                disjoint_training_turns=int(turns),
                min_held_targets_per_lens=small,
            )
            if duration < 120 or turns < 2 or small < 50:
                report["warnings"].append(
                    "refit skipped: needs 120 moving seconds, two disjoint training turns of at least 12°, and 50 held targets per lens"
                )
            else:
                try:
                    fit = candidate(old, train)
                    fresh_targets = target_map()
                    q = check(fit, hh, fresh_targets)
                    ok, scores = paired(held, fresh_targets, old)
                    report.update(refit_measurements=q, paired_scores=scores)
                    if ok and not gross(q, base, fit):
                        saved = dict(saved, cameras=fit)
                        report["selected"] = "refit"
                    else:
                        report["warnings"].append(
                            "refit did not improve paired held-out evidence; retained stored rig"
                        )
                except (IndexError, ValueError, np.linalg.LinAlgError, cv.error) as e:
                    report["warnings"].append(
                        f"refit rejected: {e}; retained stored rig"
                    )
    write(file, report)
    write("calib/rig.json", saved)
    print("selected", report["selected"], "warnings", report["warnings"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "baseline":
        baseline()
    elif sys.argv[1] == "reference-panel":
        W.mkdir(parents=True, exist_ok=True)
        binlink(HOME / "work/calib/build/rig_ba", W / "build/rig_ba")
        panels, _ = samples()
        write("measure.json", check(read(HOME / "calib/rig.json")["cameras"], panels))
