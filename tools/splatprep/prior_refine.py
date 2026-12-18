"""Refine known camera poses (iPhone / ARKit captures) instead of solving them from scratch.

ARKit poses are good but drift slowly in heading (≈ 1° over a room scan, measured on a 649-frame bedroom
capture against full SfM). Full SfM fixes that (+2.5 dB held-out PSNR) but re-solves what ARKit already
knows. This module keeps the ARKit poses and intrinsics as the starting point:

1. pairs: frames that look at the same place (look-at points close, view axes < 60° apart) plus a short
   sequential window — the revisits are what pin down drift;
2. ``pose_ba.align_to_matches``: poses corrected from the photo matches alone, which undoes the jumps ARKit makes
   when it relocalises (triangulating from the recorded poses would throw away the matches that show them);
3. ``point_triangulator`` with those poses (no mapper, nothing to register or fail);
4. ``pose_ba.adjust`` refining poses and points with the intrinsics fixed (they stay ARKit's per-frame values):
   robust to wrong matches, weakly held to each recorded pose and firmly to the recorded motion between
   neighbouring frames. Then triangulate and adjust once more with the corrected poses. COLMAP's own
   ``bundle_adjuster`` forgets the recorded poses, and moved cameras up to 27 cm when a tenth of the
   matches changed (ROADMAP Q6);
5. sanity: if the corrections look implausible, keep the prior poses and say which check failed.

The result stays in the capture's frame, with its scale and gravity; the caller must not fit it to the priors again.
"""

from __future__ import annotations

import math
import shutil
import sqlite3
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .colmap_model import Reconstruction, find_models, read_model
from .errors import SplatPrepError
from .mapper import run_logged

#: Use refinement when at least this share of images has a prior pose with intrinsics.
MIN_PRIOR_COVERAGE = 0.9
#: Corrections larger than this (median) mean the priors and the images disagree badly: keep the priors.
MAX_MEDIAN_ROT_DEG = 3.0
MAX_MEDIAN_POS_FRACTION = 0.05   # of the camera extent
#: A frame with fewer triangulated points than this (or 10 % of the median) is reported as weak: its correction comes
#: mostly from its neighbours, through the recorded motion between them.
MIN_FRAME_OBSERVATIONS = 60

Pair = Tuple[int, int]


def lookat_pairs(c2ws: Dict[int, np.ndarray], k: int = 10, window: int = 4, max_angle_deg: float = 60.0,
                 depth: Optional[float] = None) -> List[Pair]:
    """Frames whose look-at points (a typical scene depth ahead) are closest, plus ``window`` sequential
    neighbours. Two views of the same wall from different spots — revisits — get paired, which is what
    corrects slow heading drift; plain centre-distance pairs mostly link consecutive frames."""
    ids = sorted(c2ws)
    if len(ids) < 2:
        return []
    C = np.stack([c2ws[i][:3, 3] for i in ids])
    Z = np.stack([c2ws[i][:3, 2] for i in ids])
    if depth is None:
        spread = np.linalg.norm(C - C.mean(0), axis=1)
        depth = max(0.5, float(np.median(spread)) * 1.2)
    T = C + Z * depth
    D = np.linalg.norm(T[:, None] - T[None], axis=2)
    D[(Z @ Z.T) < math.cos(math.radians(max_angle_deg))] = np.inf
    np.fill_diagonal(D, np.inf)
    out = set()
    kk = min(k, len(ids) - 1)
    for a in range(len(ids)):
        for b in np.argsort(D[a])[:kk]:
            if np.isfinite(D[a, b]):
                i, j = ids[a], ids[int(b)]
                out.add((min(i, j), max(i, j)))
        for d in range(1, window + 1):
            if a + d < len(ids):
                out.add((ids[a], ids[a + d]))
    return sorted(out)


def set_prior_cameras(db: Path, names: Sequence[str], priors: dict) -> int:
    """Give every image with prior intrinsics its own PINHOLE camera (ARKit focal varies per frame with
    focus). Returns how many images got one."""
    con = sqlite3.connect(str(db))
    try:
        cur = con.cursor()
        rows = cur.execute("SELECT image_id, name, camera_id FROM images").fetchall()
        cams = {cid: (w, h) for cid, w, h in cur.execute("SELECT camera_id, width, height FROM cameras")}
        nxt = (cur.execute("SELECT MAX(camera_id) FROM cameras").fetchone()[0] or 0) + 1
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rigs = {"rigs", "frames", "frame_data"} <= tables   # COLMAP 4: every frame belongs to a rig of cameras
        done = 0
        for iid, name, cid in rows:
            p = priors.get(name)
            if p is None or p.intrinsics is None:
                continue
            w, h = cams[cid]
            fx, fy, cx, cy = [float(v) for v in p.intrinsics]
            params = np.array([fx, fy, cx, cy], np.float64).tobytes()
            cur.execute("INSERT INTO cameras (camera_id, model, width, height, params, prior_focal_length) "
                        "VALUES (?, ?, ?, ?, ?, 1)", (nxt, 1, w, h, params))   # 1 = PINHOLE
            cur.execute("UPDATE images SET camera_id = ? WHERE image_id = ?", (nxt, iid))
            if rigs:
                # its own single-camera rig, and the image's frame moved onto it (a frame whose rig doesn't
                # contain its camera aborts COLMAP: "existing_frame.RigId() == frame.RigId()")
                cur.execute("INSERT INTO rigs (ref_sensor_id, ref_sensor_type) VALUES (?, 0)", (nxt,))
                rig = cur.lastrowid
                row = cur.execute("SELECT frame_id FROM frame_data WHERE data_id = ? AND sensor_type = 0", (iid,)).fetchone()
                if row:
                    cur.execute("UPDATE frames SET rig_id = ? WHERE frame_id = ?", (rig, row[0]))
                    cur.execute("UPDATE frame_data SET sensor_id = ? WHERE data_id = ? AND sensor_type = 0", (nxt, iid))
            nxt += 1
            done += 1
        if rigs:   # drop rigs no frame uses any more (the original shared camera's)
            cur.execute("DELETE FROM rigs WHERE rig_id NOT IN (SELECT DISTINCT rig_id FROM frames)")
            cur.execute("DELETE FROM rig_sensors WHERE rig_id NOT IN (SELECT rig_id FROM rigs)")
        con.commit()
        return done
    finally:
        con.close()


def _rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def write_prior_model(db: Path, priors: dict, out: Path) -> int:
    """COLMAP text model (cameras, images with prior poses, no points) using the database's ids."""
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db))
    try:
        cams = con.execute("SELECT camera_id, model, width, height, params FROM cameras").fetchall()
        imgs = con.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    finally:
        con.close()
    names = {1: "PINHOLE", 0: "SIMPLE_PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV"}
    used = set()
    n = 0
    with open(out / "images.txt", "w") as fi:
        for iid, name, cid in imgs:
            p = priors.get(name)
            if p is None:
                continue
            R = p.c2w[:3, :3].T
            t = -R @ p.c2w[:3, 3]
            q = _rotmat_to_qvec(R)
            fi.write(f"{iid} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {cid} {name}\n\n")
            used.add(cid)
            n += 1
    with open(out / "cameras.txt", "w") as fc:
        for cid, model, w, h, params in cams:
            if cid in used:
                pr = np.frombuffer(params, np.float64)
                fc.write(f"{cid} {names.get(model, 'PINHOLE')} {w} {h} " + " ".join(f"{v:.10g}" for v in pr) + "\n")
    (out / "points3D.txt").write_text("")
    return n


def pair_matches(db: Path, names: Sequence[str]):
    """Verified matches of the database for ``pose_ba.align_to_matches``: (intrinsics (N, 4), [(i, j, uv, uv)])."""
    from .colmap_model import Camera

    index = {n: k for k, n in enumerate(names)}
    models = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV"}
    con = sqlite3.connect(str(db))
    try:
        cams = {c: Camera(c, models.get(m, "PINHOLE"), w, h, np.frombuffer(p, np.float64)).pinhole()
                for c, m, w, h, p in con.execute("SELECT camera_id, model, width, height, params FROM cameras")}
        rows = [(i, index[n], c) for i, n, c in con.execute("SELECT image_id, name, camera_id FROM images") if n in index]
        frame = {i: k for i, k, _ in rows}
        K = np.ones((len(names), 4))
        for _, k, c in rows:
            K[k] = cams[c]
        kp = {i: np.frombuffer(b, np.float32).reshape(r, c)[:, :2]
              for i, r, c, b in con.execute("SELECT image_id, rows, cols, data FROM keypoints WHERE rows > 0")}
        pairs = []
        for pid, r, c, b in con.execute("SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0"):
            j = pid % 2147483647
            i = (pid - j) // 2147483647
            if i in frame and j in frame and i in kp and j in kp:
                m = np.frombuffer(b, np.uint32).reshape(r, c)
                pairs.append((frame[i], frame[j], kp[i][m[:, 0]], kp[j][m[:, 1]]))
    finally:
        con.close()
    return K, pairs


def _largest(root: Path) -> Path:
    ms = find_models(root)
    if not ms:
        raise SplatPrepError(f"COLMAP wrote no model in {root}")
    return max(ms, key=lambda p: len(read_model(p).images))


def _rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2))))


_PYCOLMAP_TRIANGULATE = r"""
import sys, pycolmap
db, img, src, tri = sys.argv[1:5]
rec = pycolmap.triangulate_points(pycolmap.Reconstruction(src), db, img, tri, clear_points=True, refine_intrinsics=False)
print(f"{rec.num_reg_images()} images, {rec.num_points3D()} points")
"""


def _triangulate(colmap: Optional[str], db: Path, image_dir: Path, src: Path, tri: Path, log_path) -> None:
    """Triangulate the verified matches with the poses in ``src``. Without a COLMAP CLI: pycolmap in a child
    interpreter (its libomp never meets torch's)."""
    if colmap is None:
        import sys

        run_logged([sys.executable, "-c", _PYCOLMAP_TRIANGULATE, str(db), str(image_dir), str(src), str(tri)], log_path, None)
        return
    run_logged([colmap, "point_triangulator", "--database_path", db, "--image_path", image_dir,
                "--input_path", src, "--output_path", tri, "--Mapper.ba_refine_focal_length", "0",
                "--Mapper.ba_refine_principal_point", "0", "--Mapper.ba_refine_extra_params", "0"], log_path, None)


def refine_poses(colmap: Optional[str], db: Path, image_dir: Path, priors: dict, work: Path,
                 log_path: Optional[Path], progress: Callable[[float, str], None],
                 unplaced: Optional[dict] = None) -> Tuple[Reconstruction, dict]:
    """Triangulate with the prior poses, then adjust poses held to the priors (twice). Returns (reconstruction, info).
    ``unplaced``: photos without a pose, placed among the result (``extra_photos.py``).
    ``colmap``: the COLMAP executable, or None to use pycolmap (Linux worker: no COLMAP CLI)."""
    from types import SimpleNamespace

    from .pose_ba import adjust, align_to_matches, drop_bad_points

    names = sorted(priors)

    def with_extras(rec: Reconstruction, info: dict) -> Tuple[Reconstruction, dict]:
        if unplaced:
            from . import extra_photos

            progress(0.9, f"placing {len(unplaced)} added photos")
            rec, info["extraPhotos"] = extra_photos.place(rec, db, unplaced, lambda poses: triangulated(poses, "x")[0],
                                                          lambda f, m: progress(0.9 + 0.09 * f, m))
            info["numRegistered"] = len(rec.images)
        return rec, info

    progress(0.02, "comparing the capture's poses with the photo matches")
    K, pairs = pair_matches(db, names)
    start, aligned = align_to_matches(names, priors, K, pairs)
    current = {n: SimpleNamespace(c2w=m) for n, m in start.items()}

    def triangulated(poses: dict, tag) -> Tuple[Reconstruction, int]:
        model, tri = work / f"poses{tag}", work / f"tri{tag}"
        for d in (model, tri):
            shutil.rmtree(d, ignore_errors=True)
        tri.mkdir(parents=True)
        n = write_prior_model(db, poses, model)
        _triangulate(colmap, db, image_dir, model, tri, log_path)
        return read_model(_largest(tri)), n

    for rnd in (1, 2):
        progress(0.1 + 0.4 * (rnd - 1), f"triangulating with {'matched' if rnd == 1 else 'refined'} poses")
        rec, n = triangulated(current, rnd)
        progress(0.3 + 0.4 * (rnd - 1), "adjusting camera poses")
        ba = adjust(rec, priors)
        if rnd == 1:
            first_error = ba.get("medianErrorBefore")
        current = {im.name: SimpleNamespace(c2w=im.c2w()) for im in rec.images.values()}
    dropped = drop_bad_points(rec)

    # How far did the poses move? Compared directly: the adjustment keeps the capture's frame and scale. (A Sim3 fit
    # through the camera centres first is meaningless when the phone hardly moved: it reported 4° on a still capture.)
    by = rec.image_by_name()
    common = [nm for nm in by if nm in priors]
    src_c = np.stack([by[nm].center() for nm in common])
    dst_c = np.stack([priors[nm].c2w[:3, 3] for nm in common])
    rot = np.array([_rot_deg(by[nm].c2w()[:3, :3], priors[nm].c2w[:3, :3]) for nm in common])
    pos = np.linalg.norm(src_c - dst_c, axis=1)
    extent = float(np.linalg.norm(dst_c - dst_c.mean(0), axis=1).max()) or 1.0
    last_error = ba.get("medianErrorAfter")      # medians: a few wrong matches decide the mean
    info = {"mode": "prior-refine", "numPriorImages": n, "numRegistered": len(rec.images),
            "medianRotationChangeDeg": round(float(np.median(rot)), 3),
            "p90RotationChangeDeg": round(float(np.percentile(rot, 90)), 3),
            "medianPositionChangeM": round(float(np.median(pos)), 4),
            "p90PositionChangeM": round(float(np.percentile(pos, 90)), 4),
            "maxPositionChangeM": round(float(pos.max()), 4),
            "medianReprojErrorBefore": first_error, "medianReprojErrorAfter": last_error,
            "iterations": ba["iterations"], "converged": ba["converged"], "droppedPoints": dropped,
            "matchAlignment": aligned}
    obs = ba["observations"]
    need = max(MIN_FRAME_OBSERVATIONS, 0.1 * float(np.median(list(obs.values()))))
    info["weakFrames"] = sum(1 for nm in common if obs.get(nm, 0) < need)
    info["minFrameObservations"] = int(need)
    far = np.argsort(-pos)[:10]
    info["largestMoves"] = [{"image": common[k], "positionM": round(float(pos[k]), 4), "rotationDeg": round(float(rot[k]), 3),
                             "observations": obs.get(common[k], 0)} for k in far]
    if log_path:
        with open(log_path, "a") as f:
            f.write("pose changes (image, metres, degrees, matches):\n" + "".join(
                f"  {nm} {pos[k]:.4f} {rot[k]:.3f} {obs.get(nm, 0)}\n" for k, nm in enumerate(common)))
    why = []
    if np.median(rot) > MAX_MEDIAN_ROT_DEG:
        why.append(f"median rotation {np.median(rot):.1f}° is over {MAX_MEDIAN_ROT_DEG:g}°")
    if np.median(pos) > MAX_MEDIAN_POS_FRACTION * extent:
        why.append(f"median move {np.median(pos):.2f} is over {MAX_MEDIAN_POS_FRACTION * 100:g} % of the capture's extent")
    if (last_error or 0) > (first_error or 0) + 1e-6:
        why.append(f"median reprojection error rose from {first_error or 0:.2f} to {last_error or 0:.2f} px")
    info["accepted"] = not why
    if why:
        info["note"] = "refinement rejected, kept the capture's poses: " + "; ".join(why)
        rec, _ = triangulated(priors, "0")          # the prior poses, which stay as they were
        rec, info = with_extras(rec, info)
        progress(1.0, info["note"])
        return rec, info
    moved = len(rec.images)
    rec, info = with_extras(rec, info)
    progress(1.0, f"refined {moved} poses ({info['weakFrames']} with few matches follow their neighbours): "
                  f"median {info['medianRotationChangeDeg']}°, {info['medianPositionChangeM'] * 100:.1f} cm; "
                  f"median reprojection error {first_error or 0:.2f} → {last_error or 0:.2f} px"
                  + (f"; placed {info['extraPhotos']['placed']} of {len(unplaced)} added photos" if unplaced else ""))
    return rec, info


def use_prior_refine(names: Sequence[str], priors: dict, request: dict) -> bool:
    mode = (request.get("priorMode") or "auto").lower()
    if mode == "solve" or not priors:
        return False
    have = sum(1 for n in names if n in priors and priors[n].intrinsics is not None)
    return mode == "refine" or have >= MIN_PRIOR_COVERAGE * len(names)
