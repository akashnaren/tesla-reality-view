#!/usr/bin/env python3
"""Build a physics-based 4-camera Model Y HW3 prior rig (fallback if night BA has too few cross-lens matches)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features, solve

def main():
    features.masks()
    meta = json.load(open(features.DATA / "meta.json"))
    cams = {}
    for i, name in enumerate(features.CAMS):
        w, h = meta["sizes"][name]
        f = float(solve.F_PRIOR[i])
        R = solve.B[i]
        t = np.array(solve.POS[i], dtype=float)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        # Equidistant fisheye distortion k1..k4 = 0 (prior); max_theta generous
        max_th = float(np.deg2rad(85 if name == "back" else 65))
        cams[name] = {
            "width": int(w),
            "height": int(h),
            "model": "OPENCV_FISHEYE",
            "params": [f, f, w * 0.5, h * 0.5, 0.0, 0.0, 0.0, 0.0],
            "T_ego_cam": T.tolist(),
            "time_offset_s": 0.0,
            "rs_readout_s": 0.0,
            "max_theta_rad": max_th,
            "mask": f"masks/{name}.png",
        }
    rig = {
        "source": "model_y_hw3_4cam_prior",
        "frame": "ego: +x forward, +y left, +z up, z=0 road",
        "cameras": cams,
    }
    features.OUT.mkdir(exist_ok=True, parents=True)
    (features.OUT / "rig.json").write_text(json.dumps(rig, indent=2))
    print("Wrote prior rig to", features.OUT / "rig.json")

if __name__ == "__main__":
    main()
