#!/usr/bin/env python3
# Canonical lifelong-map tool; generated data stays outside the source tree.
"""Loader for the reference-map FOLDER (schema v2). One import for stage-1 (online
localization) and stage-2 (merge) — reads plain files, no rtabmap DB driver.

    from map_folder import MapFolder
    m = MapFolder("results/maps/map_0421_v1")
    m.ids                      # sorted KF ids
    m.poses[id]  -> (x,y,yaw)  # SE2, base_link in map
    m.desc("eigen")            # (K,2048) L2-normed, row k <-> m.ids[k]
    m.T_base_camera            # 4x4, maps camera-optical pts -> base_link (== reloc bt())
    m.fx, m.fy, m.cx, m.cy
    m.occ, m.occ_res, m.occ_origin          # int8 grid (-1/0/100), m/cell, [x,y]
    m.image(id) / m.depth(id) / m.cells(id) / m.features(id)   # lazy per-KF
    m.world_to_cell(x,y) / m.cell_to_world(r,c)
"""
import os, math
from hashlib import sha256
from pathlib import Path
import numpy as np, yaml

_BASE_TO_OPTICAL = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])


def map_digest(directory):
    root = Path(directory)
    metadata = sha256((root / "meta.yaml").read_bytes()).digest()
    poses = sha256((root / "poses/poses.txt").read_bytes()).digest()
    return sha256(metadata + poses).hexdigest()


def _rz(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class MapFolder:
    def __init__(self, path):
        self.path = path.rstrip("/")
        with open(f"{self.path}/meta.yaml", encoding="utf-8") as metadata:
            self.meta = yaml.safe_load(metadata)
        assert self.meta.get("schema_version") == 2, "not a schema-v2 map folder"

        # poses.txt: id x y yaw stamp weight obs_count
        self.poses, self.stamp, self.weight, self.obs_count = {}, {}, {}, {}
        for ln in open(f"{self.path}/poses/poses.txt"):
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split()
            i = int(p[0])
            self.poses[i] = (float(p[1]), float(p[2]), float(p[3]))
            if len(p) >= 7:
                self.stamp[i] = float(p[4]); self.weight[i] = int(p[5]); self.obs_count[i] = int(p[6])
        self.ids = sorted(self.poses)
        self._row = {i: k for k, i in enumerate(self.ids)}  # id -> descriptor row

        # camera
        ci = self.meta["camera"]["intrinsics"]
        self.fx, self.fy, self.cx, self.cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]
        self.width, self.height = ci.get("width"), ci.get("height")
        e = self.meta["camera"]["T_base_camera"]
        self.T_base_camera = np.eye(4)
        self.T_base_camera[:3, :3] = _rz(e["yaw_deg"]) @ _BASE_TO_OPTICAL.T
        self.T_base_camera[:3, 3] = [e["forward_x"], e["left_y"], e.get("z", 0.0)]

        # occupancy (optional)
        self.occ = self.occ_res = self.occ_origin = None
        mp = f"{self.path}/occupancy/map.npy"
        if os.path.exists(mp):
            self.occ = np.load(mp)
            o = self.meta.get("occupancy") or {}
            self.occ_res = o.get("resolution"); self.occ_origin = (o.get("origin") or [0, 0, 0])[:2]

        self._desc_cache = {}

    # ---- poses ----
    def poses_array(self):
        return np.array([self.poses[i] for i in self.ids], np.float64)  # (N,3) x y yaw

    # ---- descriptors (VPR) ----
    def desc(self, kind="eigen"):
        if kind not in self._desc_cache:
            known = {"eigen": "desc_eigen.npy", "anyloc_s": "desc_anyloc_s.npy",
                  "anyloc_g": "desc_anyloc_g.npy",
                  "anyloc_s_bg": "desc_anyloc_s_bg.npy",
                  "anyloc_s_bgw": "desc_anyloc_s_bgw.npy"}
            fn = known.get(kind, f"desc_{kind}.npy")
            self._desc_cache[kind] = np.load(f"{self.path}/descriptors/{fn}")
        return self._desc_cache[kind]

    def row_of(self, kf_id):
        return self._row[kf_id]

    # ---- lazy per-KF ----
    def image(self, kf_id):
        import cv2
        return cv2.imread(f"{self.path}/images/{kf_id:04d}.jpg")

    def depth(self, kf_id):
        import cv2
        return cv2.imread(f"{self.path}/depth/{kf_id:04d}.png", cv2.IMREAD_UNCHANGED)

    def cells(self, kf_id):
        return np.load(f"{self.path}/cells/{kf_id:04d}.npy")   # (N,2) base-local m

    def features(self, kf_id):
        d = np.load(f"{self.path}/features/{kf_id:04d}.npz")
        return d["kp_xy"], d["kp_desc"], d["kp_3d"]

    # ---- occupancy world<->cell ----
    def world_to_cell(self, x, y):
        c = int((x - self.occ_origin[0]) / self.occ_res)
        r = int((y - self.occ_origin[1]) / self.occ_res)  # row 0 = y_min (numpy origin='lower')
        return r, c

    def cell_to_world(self, r, c):
        return self.occ_origin[0] + (c + 0.5) * self.occ_res, self.occ_origin[1] + (r + 0.5) * self.occ_res

    def __repr__(self):
        return (f"<MapFolder {self.meta['name']} v{self.meta['version']} "
                f"{len(self.ids)}KF fx={self.fx} desc={list((self.meta.get('descriptors') or {}).keys())}>")


if __name__ == "__main__":
    import sys
    m = MapFolder(sys.argv[1]); print(m)
    print("ids[:5]", m.ids[:5])
    print("pose[first]", m.poses[m.ids[0]], "stamp", m.stamp.get(m.ids[0]))
    print("T_base_camera=\n", np.round(m.T_base_camera, 4))
    if os.path.exists(f"{m.path}/descriptors/desc_eigen.npy"):
        print("desc eigen", m.desc("eigen").shape)
    if m.occ is not None:
        print("occ", m.occ.shape, "res", m.occ_res, "origin", m.occ_origin,
              "occ-cells", int((m.occ == 100).sum()))
