"""Places photos without a recorded pose among a capture's refined poses (ultra-wide photos added to a LiDAR scan).

ARKit doesn't offer the ultra-wide camera, so such photos arrive with a focal length from the lens's stated field of
view and nothing else. The capture around them is already solved and metric, so they need no mapper:

1. each is matched with capture frames spread over the whole scene (``extra_pairs``), and with the other photos;
2. its matches with triangulated points give its pose (PnP with RANSAC);
3. the poses of all photos of one lens are refined together against those points, with one correction of its stated
   focal length: from a single photo of a flat scene, a longer lens and a longer distance look the same;
4. the points are triangulated again with the placed photos, and the ones left over get another try.

The capture's own poses never move here.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .colmap_model import Reconstruction

Pair = Tuple[int, int]

#: Capture frames each photo is matched with.
SPREAD_FRAMES = 80
#: Fewest matches with the scan's points that agree on a pose, and the share of the photo's matches they must be.
MIN_INLIERS = 25
MIN_INLIER_SHARE = 0.15
#: RANSAC tolerance as a share of the photo's longest side: the focal length starts out a few per cent off.
RANSAC_SHARE = 0.004
#: A focal length further than this from the lens's stated one is a misfit, not a lens.
MAX_FOCAL_CHANGE = 0.12
#: Photos of one size whose stated focal lengths are this close came through the same lens (focusing changes them a little).
SAME_LENS = 0.02
#: Most rounds of choosing matches and refining a lens.
FOCAL_STEPS = 25
ROUNDS = 3


def spread_frames(c2ws: Dict[int, np.ndarray], count: int = SPREAD_FRAMES) -> List[int]:
    """Frames that together show the whole scene: each next one looks at the place furthest from those chosen."""
    ids = sorted(c2ws)
    if len(ids) <= count:
        return ids
    C = np.stack([c2ws[i][:3, 3] for i in ids])
    Z = np.stack([c2ws[i][:3, 2] for i in ids])
    size = max(float(np.median(np.linalg.norm(C - C.mean(0), axis=1))), 1e-6)
    F = np.hstack([C / size, Z])          # where it stands and which way it looks
    chosen = [0]
    d = np.linalg.norm(F - F[0], axis=1)
    while len(chosen) < count:
        k = int(d.argmax())
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(F - F[k], axis=1))
    return sorted(ids[k] for k in chosen)


def extra_pairs(c2ws: Dict[int, np.ndarray], extras: Sequence[int], count: int = SPREAD_FRAMES, among: int = 12) -> List[Pair]:
    """Pairs of every photo without a pose: with ``spread_frames``, and with the photos taken around it."""
    out = set()
    near = spread_frames(c2ws, count)
    ex = sorted(extras)
    for a, i in enumerate(ex):
        out.update((min(i, j), max(i, j)) for j in near)
        out.update((i, j) for j in ex[a + 1:a + 1 + among])
    return sorted(out)


def _database(db: Path, names: Sequence[str]):
    """(image ids by name, camera of each, keypoints, verified matches per image of ``names``)."""
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute("SELECT image_id, name, camera_id FROM images").fetchall()
        ids = {n: i for i, n, _ in rows}
        cams = {n: c for _, n, c in rows}
        mine = {ids[n] for n in names if n in ids}
        kp = {i: np.frombuffer(b, np.float32).reshape(r, c)[:, :2].astype(float)
              for i, r, c, b in con.execute("SELECT image_id, rows, cols, data FROM keypoints WHERE rows > 0") if i in mine}
        matches: Dict[int, List[Tuple[int, np.ndarray, np.ndarray]]] = {i: [] for i in mine}
        for pid, r, c, b in con.execute("SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0"):
            j = pid % 2147483647
            i = (pid - j) // 2147483647
            if i in mine or j in mine:
                m = np.frombuffer(b, np.uint32).reshape(r, c).astype(np.int64)
                if i in mine:
                    matches[i].append((j, m[:, 0], m[:, 1]))
                if j in mine:
                    matches[j].append((i, m[:, 1], m[:, 0]))
        return ids, cams, kp, matches
    finally:
        con.close()


def _set_focal(db: Path, camera: int, f: float) -> None:
    con = sqlite3.connect(str(db))
    try:
        p = np.frombuffer(con.execute("SELECT params FROM cameras WHERE camera_id = ?", (camera,)).fetchone()[0], np.float64).copy()
        p[0] = p[1] = f                   # PINHOLE
        con.execute("UPDATE cameras SET params = ? WHERE camera_id = ?", (p.tobytes(), camera))
        con.commit()
    finally:
        con.close()


def correspondences(rec: Reconstruction, matches: Sequence[Tuple[int, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """(keypoint indices, 3D points) of one photo: every keypoint with the point most of its matches agree on."""
    kps, pts = [], []
    for other, mine, theirs in matches:
        im = rec.images.get(other)
        if im is None or not len(im.point3D_ids):
            continue
        ok = theirs < len(im.point3D_ids)
        p = np.full(len(theirs), -1, np.int64)
        p[ok] = np.asarray(im.point3D_ids, np.int64)[theirs[ok]]
        kps.append(mine[p >= 0]); pts.append(p[p >= 0])
    if not kps or not sum(map(len, kps)):
        return np.zeros(0, np.int64), np.zeros((0, 3))
    both, votes = np.unique(np.column_stack([np.concatenate(kps), np.concatenate(pts)]), axis=0, return_counts=True)
    order = np.lexsort((-votes, both[:, 0]))
    both = both[order]
    first = np.r_[True, both[1:, 0] != both[:-1, 0]]
    both = both[first]
    return both[:, 0], np.stack([rec.points3D[int(i)].xyz for i in both[:, 1]]).astype(float)


def _pnp(uv: np.ndarray, X: np.ndarray, f: float, centre: np.ndarray, tolerance: float):
    """(rotation vector, translation, inliers) world-to-camera, or None."""
    import cv2

    if len(uv) < MIN_INLIERS:
        return None
    K = np.array([[f, 0, centre[0]], [0, f, centre[1]], [0, 0, 1]], float)
    cv2.setRNGSeed(0)
    ok, r, t, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=10000, reprojectionError=tolerance,
                                       confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < max(MIN_INLIERS, MIN_INLIER_SHARE * len(uv)):
        return None
    inl = inl.ravel()
    r, t = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, r, t)
    return r.ravel(), t.ravel(), inl


def lenses(unplaced: dict) -> Dict[str, int]:
    """Photo → number of the lens it was taken with."""
    out: Dict[str, int] = {}
    last, k = None, -1
    for n in sorted(unplaced, key=lambda n: (tuple(unplaced[n].intrinsics[2:]), unplaced[n].intrinsics[0], n)):
        f, centre = float(unplaced[n].intrinsics[0]), tuple(unplaced[n].intrinsics[2:])
        if last is None or centre != last[1] or f > last[0] * (1 + SAME_LENS):
            k += 1
        out[n], last = k, (f, centre)
    return out


def _refine(views: list, f0: np.ndarray, centres: np.ndarray, scale: float, start: float) -> Tuple[float, np.ndarray]:
    """One factor on the stated focal lengths ``f0`` and all poses of a lens, against fixed points.
    ``views``: (r, t, uv, X) per photo."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation

    x0 = np.r_[start, np.concatenate([np.r_[r, t] for r, t, _, _ in views])]
    rows = np.cumsum([0] + [2 * len(v[2]) for v in views])
    S = lil_matrix((rows[-1], len(x0)), dtype=np.int8)
    S[:, 0] = 1
    for k in range(len(views)):
        S[rows[k]:rows[k + 1], 1 + 6 * k:7 + 6 * k] = 1

    def residuals(x):
        out = np.empty(rows[-1])
        for k, (_, _, uv, X) in enumerate(views):
            q = x[1 + 6 * k:7 + 6 * k]
            c = Rotation.from_rotvec(q[:3]).apply(X) + q[3:]
            z = np.where(c[:, 2] > 1e-3, c[:, 2], 1e-3)
            out[rows[k]:rows[k + 1]] = ((x[0] * f0[k] * c[:, :2] / z[:, None] + centres[k] - uv) / scale).ravel()
        return out

    s = least_squares(residuals, x0, jac_sparsity=S, loss="cauchy", x_scale="jac", max_nfev=60)
    return float(s.x[0]), s.x[1:].reshape(-1, 6)


def _within(view, f: float, centre: np.ndarray, uv: np.ndarray, X: np.ndarray, tolerance: float) -> np.ndarray:
    """Which matches of one photo its pose explains to ``tolerance`` pixels."""
    from scipy.spatial.transform import Rotation

    c = Rotation.from_rotvec(view[:3]).apply(X) + view[3:]
    z = np.where(c[:, 2] > 1e-3, c[:, 2], 1e-3)
    return (c[:, 2] > 1e-3) & (np.linalg.norm(f * c[:, :2] / z[:, None] + centre - uv, axis=1) < tolerance)


def _refine_lens(views: list, f0: np.ndarray, centres: np.ndarray, scale: float, start: float, tolerance: float):
    """``_refine``, choosing the matches again each time the focal length moves. The first choice was made with the stated
    focal length and so speaks for it: refined once, a lens stated 4 % off was corrected by less than 1 %.
    ``views``: (r, t, uv, X) per photo with ALL its matches. Returns (factor, poses, the matches used per photo)."""
    s, poses = start, np.stack([np.r_[r, t] for r, t, _, _ in views])
    use = None
    for _ in range(FOCAL_STEPS):
        now = [_within(q, s * f, c, uv, X, tolerance) for q, f, c, (_, _, uv, X) in zip(poses, f0, centres, views)]
        # a photo that loses its matches keeps the ones it had
        use = [n if use is None or n.sum() >= MIN_INLIERS else u for n, u in zip(now, use or now)]
        before = s
        s, poses = _refine([(q[:3], q[3:], uv[u], X[u]) for q, u, (_, _, uv, X) in zip(poses, use, views)], f0, centres, scale, s)
        if abs(s - before) < 2e-4:
            break
    return s, poses, use


def place(rec: Reconstruction, db: Path, unplaced: dict, triangulate: Callable[[dict], Reconstruction],
          progress: Callable[[float, str], None] = lambda f, m: None) -> Tuple[Reconstruction, dict]:
    """Adds the photos of ``unplaced`` (name → frame with ``intrinsics``) to ``rec`` where the matches fix their pose.
    ``triangulate``: poses by name (``.c2w``) → a new reconstruction. Returns (reconstruction, what happened)."""
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    names = sorted(unplaced)
    ids, cams, kp, matches = _database(db, names)
    posed = {im.name: SimpleNamespace(c2w=im.c2w()) for im in rec.images.values()}
    done: Dict[str, SimpleNamespace] = {}
    factor: Dict[int, float] = {}         # by lens: true focal length / stated
    lens = lenses(unplaced)
    stated = {n: float(unplaced[n].intrinsics[0]) for n in names}
    facts: Dict[str, dict] = {}
    for rnd in range(ROUNDS):
        found = {}
        for n in names:
            if n not in ids or ids[n] not in kp:
                continue
            k, X = correspondences(rec, matches[ids[n]])
            uv = kp[ids[n]][k]
            side = 2 * float(max(unplaced[n].intrinsics[2:]))
            # the lens is known better once one round has measured it
            tol = RANSAC_SHARE * side * (0.5 if lens[n] in factor else 1.0)
            p = _pnp(uv, X, stated[n] * factor.get(lens[n], 1.0), np.asarray(unplaced[n].intrinsics[2:], float), tol)
            if p is not None:
                found[n] = (p[0], p[1], uv, X, side)
        if len(found) <= len(done) and rnd:
            break
        for group in sorted({lens[n] for n in found}):
            mine = [n for n in found if lens[n] == group]
            before = factor.get(group, 1.0)
            centres = np.stack([np.asarray(unplaced[n].intrinsics[2:], float) for n in mine])
            scale = max(1.0, 0.0005 * found[mine[0]][4])
            s, poses, use = _refine_lens([found[n][:4] for n in mine], np.array([stated[n] for n in mine]), centres, scale,
                                         before, RANSAC_SHARE * found[mine[0]][4])
            if abs(s - 1) > MAX_FOCAL_CHANGE:
                s, poses = before, np.stack([np.r_[found[n][0], found[n][1]] for n in mine])
            factor[group] = s
            for k, n in enumerate(mine):
                f = s * stated[n]
                R = Rotation.from_rotvec(poses[k, :3]).as_matrix()
                m = np.eye(4)
                m[:3, :3], m[:3, 3] = R.T, -R.T @ poses[k, 3:]
                done[n] = SimpleNamespace(c2w=m)
                uv, X = found[n][2][use[k]], found[n][3][use[k]]
                c = X @ R.T + poses[k, 3:]
                err = np.linalg.norm(f * c[:, :2] / c[:, 2:] + centres[k] - uv, axis=1)
                facts[n] = {"matches": len(uv), "medianErrorPx": round(float(np.median(err)), 2)}
                _set_focal(db, cams[n], f)
        if not done:
            break
        progress((rnd + 1) / ROUNDS, f"placed {len(done)} of {len(names)} added photos")
        rec = triangulate({**posed, **done})
        if len(done) == len(names) and rnd:
            break
    missing = [n for n in names if n not in done]
    info = {"given": len(names), "placed": len(done), "notPlaced": missing, "photos": facts,
            "focalFactor": [round(factor[g], 4) for g in sorted(factor)],
            "medianErrorPx": round(float(np.median([q["medianErrorPx"] for q in facts.values()])), 2) if facts else None}
    return rec, info
