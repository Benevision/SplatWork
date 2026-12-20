"""Real size for rigs whose lenses sit apart (iPhone wide + ultra-wide pairs, stereo cameras).

COLMAP's mappers are given the metres between the lenses, but the size they return is arbitrary: global positioning
starts from random positions, and its bundle adjustment holds the distance between two cameras fixed, so a wrong size is
never corrected. An iPhone stereo capture of a bedroom came out 100 times too large (ROADMAP Q14).

After mapping, the size is measured from the photos of each frame: a point at depth z shifts between two lenses a known
distance apart by baseline / z. Every verified match of a frame whose point the solve knows gives one reading of the
size. They are fitted together with a small error in the angle between the lenses and in the second lens's focal length,
which shift points regardless of their depth and would otherwise pass for size. The solve is then rescaled, its points
are triangulated again (with the lenses in the right place more matches fit) and everything is adjusted with the size
left free. Repeated until the size stops changing.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .colmap_model import Reconstruction

#: Fewer matches with a known point than this say nothing about the size.
MIN_MATCHES = 200
#: The size is used only when its relative standard error is below this.
MAX_ERROR = 0.1
#: Rounds of rescaling and adjusting; they stop when the size changes by less than SETTLED (the size of a bedroom capture
#: came within 1-3 % of its LiDAR scan, so more rounds only cost time).
ROUNDS = 8
SETTLED = 0.02
#: A solve whose quarters (by time) differ in size by more than this has parts that don't belong together.
PARTS_DIFFER = 1.3


def frame_matches(db: Path, rig_names: Dict[int, Tuple[int, int]]) -> List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Verified matches between two lenses of one frame: (image a, image b, keypoint indices a, pixels a, pixels b).
    ``rig_names``: image id → (frame, sensor); a is the lower sensor."""
    con = sqlite3.connect(str(db))
    try:
        rows = []
        for pid, r, c, b in con.execute("SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0"):
            j = pid % 2147483647
            i = (pid - j) // 2147483647
            if i in rig_names and j in rig_names and rig_names[i][0] == rig_names[j][0]:
                m = np.frombuffer(b, np.uint32).reshape(r, c).astype(np.int64)
                rows.append((i, j, m[:, 0], m[:, 1]) if rig_names[i][1] < rig_names[j][1] else (j, i, m[:, 1], m[:, 0]))
        want = {i for row in rows for i in row[:2]}
        kp = {i: np.frombuffer(b, np.float32).reshape(r, c)[:, :2].astype(float)
              for i, r, c, b in con.execute("SELECT image_id, rows, cols, data FROM keypoints WHERE rows > 0") if i in want}
        return [(i, j, mi, kp[i][mi], kp[j][mj]) for i, j, mi, mj in rows]
    finally:
        con.close()


def _normalised(cam, uv: np.ndarray) -> np.ndarray:
    """Pixels → undistorted normalised coordinates (radial / tangential terms by fixed-point iteration)."""
    fx, fy, cx, cy = cam.pinhole()
    d = (uv - [cx, cy]) / [fx, fy]
    k = cam.distortion()
    k1, k2, p1, p2 = (list(k) + [0.0] * 4)[:4]
    x = d.copy()
    for _ in range(10 if cam.has_distortion() else 0):
        r2 = (x * x).sum(1)
        rad = 1 + k1 * r2 + k2 * r2 * r2
        tx = 2 * p1 * x[:, 0] * x[:, 1] + p2 * (r2 + 2 * x[:, 0] ** 2)
        ty = p1 * (r2 + 2 * x[:, 1] ** 2) + 2 * p2 * x[:, 0] * x[:, 1]
        x = (d - np.stack([tx, ty], 1)) / rad[:, None]
    return x


def fit_size(X: np.ndarray, y: np.ndarray, R: np.ndarray, t: np.ndarray, f: float, start: float = 1.0) -> Optional[dict]:
    """The factor that makes the solve metric. ``X``: points in lens a's frame (the solve's size); ``y``: where lens b saw
    them (normalised); ``R``, ``t``: b_from_a with ``t`` in metres; ``f``: b's focal length, to weigh errors in pixels.

    b sees R X + q t, where 1 / q is the factor: the solve's own unit per metre. Linear in q for distant points and
    nearly so for close ones, so a few Gauss-Newton steps with a robust (Cauchy, 1 px) weight are enough."""
    q, nuis = 1.0 / start, np.zeros(4)      # small rotation of b (3), relative focal error of b
    Xb0 = X @ R.T
    for it in range(60):
        P = Xb0 + np.cross(nuis[:3], Xb0) + q * t
        ok = P[:, 2] > 1e-9
        z = np.where(ok, P[:, 2], 1.0)
        u = P[:, :2] / z[:, None]
        r = f * ((1 + nuis[3]) * u - y)

        def down(D):       # derivative of the projection along a change D of the point
            return f * (1 + nuis[3]) * (D[:, :2] - u * D[:, 2:3]) / z[:, None]

        J = np.stack([down(np.broadcast_to(t, P.shape))] + [down(np.cross(e, Xb0)) for e in np.eye(3)] + [f * u], 2)   # n×2×5
        e = np.linalg.norm(r, axis=1)
        w = np.where(ok, 1 / (1 + (e / max(1.0, 1.5 * np.median(e[ok]) if it < 5 and ok.any() else 1.0)) ** 2), 0.0)
        # angle and focal are known well: 0.5 degrees and 5 % (they only take what depth can't explain)
        prior = np.diag([0.0] + [(1 / np.radians(0.5)) ** 2] * 3 + [(1 / 0.05) ** 2])
        H = np.einsum("nij,n,nik->jk", J, w, J) + prior
        g = np.einsum("nij,n,ni->j", J, w, r) + prior @ np.r_[0.0, nuis]
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            return None
        q_new = q + step[0]
        q = q_new if q_new > 0 else q / 4
        nuis = nuis + step[1:]
        if it > 8 and abs(step[0]) < 1e-5 * q:
            break
    var = float((w * e * e).sum() / max(w.sum() - 5, 1))
    # matches of one photo share their errors: counted as a tenth
    err = float(np.sqrt(np.linalg.inv(H)[0, 0] * max(var, 0.05) * 10)) / q
    return {"factor": float(1.0 / q), "error": float(err), "matches": int((w > 0.2).sum()),
            "angleDeg": round(float(np.degrees(np.linalg.norm(nuis[:3]))), 3), "focal": round(float(nuis[3]), 4)}


def parts_agree(rec: Reconstruction, db: Path, frames: Dict[str, Tuple[int, int]], rig: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> bool:
    """Whether the quarters of a capture, measured on their own, have the same size (quarters that can't tell are skipped)."""
    order = sorted({f for f, _ in frames.values()})
    sizes = []
    for part in np.array_split(order, 4):
        keep = set(int(f) for f in part)
        m = measure(rec, db, {n: v for n, v in frames.items() if v[0] in keep}, rig)
        if m is not None and m["error"] < MAX_ERROR:
            sizes.append(m["factor"])
    return len(sizes) < 2 or max(sizes) / min(sizes) < PARTS_DIFFER


def measure(rec: Reconstruction, db: Path, frames: Dict[str, Tuple[int, int]], rig: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> Optional[dict]:
    """Size of a solve from its lens pairs. ``frames``: image name → (frame, sensor); ``rig``: sensor → (rig_from_cam
    rotation, centre in metres). None when there is too little to tell."""
    ids = {im.id: frames[im.name] for im in rec.images.values() if im.name in frames}
    by: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    for a, b, ka, _, uvb in frame_matches(db, ids):
        ia, ib = rec.images[a], rec.images[b]
        if len(ia.point3D_ids) <= ka.max(initial=-1):
            continue
        pid = ia.point3D_ids[ka]
        # points other frames saw too: their depth comes from the camera's movement, at the solve's own size
        ok = np.array([int(p) in rec.points3D and len(set(ids[int(i)][0] for i in rec.points3D[int(p)].image_ids if int(i) in ids)) > 1
                       for p in pid], bool)
        if ok.sum() < 8:
            continue
        W = ia.w2c()
        X = np.stack([rec.points3D[int(p)].xyz for p in pid[ok]]) @ W[:3, :3].T + W[:3, 3]
        by.setdefault((ids[a][1], ids[b][1]), []).append((X, _normalised(rec.cameras[ib.camera_id], uvb[ok])))
    best = None
    for (a, b), rows in by.items():
        (Ra, ca), (Rb, cb) = rig[a], rig[b]
        R, t = Rb.T @ Ra, Rb.T @ (ca - cb)
        if np.linalg.norm(t) < 1e-6:
            continue
        X, y = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
        if len(X) < MIN_MATCHES:
            continue
        f = float(np.mean([rec.cameras[im.camera_id].pinhole()[0] for im in rec.images.values() if ids.get(im.id, (0, -1))[1] == b]))
        depth = float(np.median(X[:, 2]))
        # the size is unknown by orders of magnitude: start where the typical point is 0.5, 2 or 8 m away
        fits = [m for m in (fit_size(X, y, R, t, f, d / max(depth, 1e-9)) for d in (0.5, 2.0, 8.0)) if m is not None]
        for m in fits:
            if best is None or m["matches"] > best["matches"] * 1.02 or (m["matches"] > best["matches"] * 0.98 and m["error"] < best["error"]):
                best = m
    return best


# pycolmap runs in a child interpreter (isolation.py). Scales the frames and points but not the lenses' distance.
_RESIZE_SCRIPT = r"""
import sys, pathlib, pycolmap
src, db, img, out, factor, fix = sys.argv[1:7]
factor, fix = float(factor), fix == "1"
rec = pycolmap.Reconstruction(src)
for fid in rec.reg_frame_ids():
    fr = rec.frame(fid)
    T = fr.rig_from_world
    fr.rig_from_world = pycolmap.Rigid3d(T.rotation, T.translation * factor)
for p in rec.points3D.values():
    p.xyz = p.xyz * factor
def adjust(rec):
    cfg = pycolmap.BundleAdjustmentConfig()
    for i in rec.reg_image_ids():
        cfg.add_image(i)
    for rid, rig in rec.rigs.items():
        for s in rig.non_ref_sensors:
            cfg.set_constant_sensor_from_rig_pose(s)
    cfg.fix_gauge(pycolmap.BundleAdjustmentGauge.UNSPECIFIED)      # the lenses' distance decides the size
    o = pycolmap.BundleAdjustmentOptions()
    o.print_summary = False
    o.refine_sensor_from_rig = False
    o.refine_focal_length = o.refine_extra_params = not fix
    o.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    o.ceres.solver_options.max_num_iterations = 40
    o.ceres.solver_options.function_tolerance = 1e-5
    pycolmap.create_default_bundle_adjuster(o, cfg, rec).solve()
out = pathlib.Path(out)
out.mkdir(parents=True, exist_ok=True)
rec = pycolmap.triangulate_points(rec, db, img, str(out), clear_points=True)
adjust(rec)
rec.update_point_3d_errors()
rec.write(str(out))
print(f"resized by {factor:.5g}", flush=True)
"""


def make_metric(model_dir: Path, database: Path, image_dir: Path, work: Path, frames: Dict[str, Tuple[int, int]],
                rig: Dict[int, Tuple[np.ndarray, np.ndarray]], log_path: Optional[Path] = None, fix_intrinsics: bool = False,
                progress: Optional[Callable[[float, str], None]] = None) -> Tuple[Optional[Reconstruction], dict]:
    """(the solve in metres, what was done). The solve is None when the size can't be told: keep the mapper's."""
    from .colmap_model import read_model
    from .device import module_installed
    from .mapper import run_logged

    progress = progress or (lambda f, m="": None)
    rec = read_model(model_dir)
    info: dict = {"rounds": []}
    if not module_installed("pycolmap"):
        return None, {**info, "status": "needs pycolmap"}
    src, total, done = Path(model_dir), 1.0, None
    for k in range(ROUNDS):
        progress(k / ROUNDS, "measuring the real size from the lens pairs")
        m = measure(rec, database, frames, rig)
        if m is None or not m["error"] < MAX_ERROR:
            info["status"] = "too few matches between the lenses" if m is None else "the lens pairs don't agree on a size"
            break
        info["rounds"].append({k2: round(v, 5) if isinstance(v, float) else v for k2, v in m.items()})
        if k and abs(m["factor"] - 1) < SETTLED:
            info["status"] = "ok"
            break
        dst = Path(work) / f"metric_{k}"
        try:
            run_logged([sys.executable, "-c", _RESIZE_SCRIPT, src, database, image_dir, dst, repr(m["factor"]), "1" if fix_intrinsics else "0"],
                       log_path, None)
            new = read_model(dst)
        except Exception as e:  # noqa: BLE001 — keep the mapper's solve
            info["status"] = f"adjusting failed: {str(e).strip().splitlines()[-1][:200] if str(e).strip() else type(e).__name__}"
            break
        if len(new.images) < len(rec.images) or not new.points3D:
            info["status"] = "adjusting failed"
            break
        rec, src, total, done = new, dst, total * m["factor"], new
    else:
        info["status"] = "ok"
    if info["status"] == "ok" and not parts_agree(rec, database, frames, rig):
        info["status"] = "parts of the solve have different sizes"
    info["factor"] = round(total, 6)
    return (done if info["status"] == "ok" else None), info
