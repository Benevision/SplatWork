"""Bundle adjustment that keeps cameras close to the poses a phone recorded (ROADMAP Q6).

COLMAP's ``bundle_adjuster`` starts from the capture poses and then forgets them: its only term is the squared
reprojection error, so a few wrong matches (the two sides of a van, a repeated fence) or a frame with little
texture can swing cameras by tens of centimetres, and slightly different matches swing them elsewhere. This solver
minimises

* reprojection error with a Cauchy loss, so wrong matches lose their pull;
* a weak pull towards every recorded pose, which fixes scale, position and tilt to the capture's;
* a firm pull towards the recorded motion between neighbouring frames. ARKit drifts slowly: frame-to-frame motion
  is precise even where the absolute pose is off. A frame with few matches therefore follows its neighbours'
  correction. The motion term has a robust loss too, for the jump ARKit makes when it relocalises.

``align_to_matches`` runs first, on the photo matches themselves. When ARKit loses track and relocalises, a run of
frames can sit 15 cm off. Triangulating from those poses discards exactly the matches that show it (they miss by
tens of pixels), so the bundle adjustment would never see them.

Intrinsics stay fixed. Levenberg-Marquardt with the points eliminated (Schur complement); numpy and scipy only.
Position tolerances are shares of the capture's extent, so the solver doesn't depend on units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .colmap_model import Reconstruction

#: Reprojection residual (px) beyond which a match starts to lose influence.
PIXEL_SCALE = 1.0
#: Standard deviation of a recorded pose: ARKit's slow drift.
ABS_ROT_DEG = 1.0
ABS_POS_FRACTION = 0.02          # of the camera extent
#: Standard deviation of the recorded motion between neighbouring frames: a floor plus a share of the motion.
REL_ROT_DEG = 0.05
REL_ROT_SHARE = 0.01
REL_POS_FRACTION = 0.0005        # of the camera extent
REL_POS_SHARE = 0.01
#: Motion residual (in standard deviations) beyond which a pair starts to lose influence.
MOTION_SCALE = 3.0
#: Match alignment: pixel scales, from tolerant (finds a jump) to strict (ignores wrong matches).
ALIGN_SCALES = (32.0, 16.0, 8.0, 4.0, 2.0)
#: Matches used per photo pair, and the shortest baseline (share of the extent) whose epipolar lines mean anything.
ALIGN_MATCHES = 60
ALIGN_MIN_BASELINE = 0.01
#: Up to this many frames the camera system is solved dense; above it, sparse.
MAX_DENSE_FRAMES = 1500


def skew(v: np.ndarray) -> np.ndarray:
    """(N, 3) -> (N, 3, 3) cross-product matrices."""
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2] = -v[:, 2], v[:, 1]
    out[:, 1, 0], out[:, 1, 2] = v[:, 2], -v[:, 0]
    out[:, 2, 0], out[:, 2, 1] = -v[:, 1], v[:, 0]
    return out


def _exp(w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(w).as_matrix()


def _log(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


@dataclass
class Problem:
    """N frames, P points, M observations. ``R`` is world-to-camera, ``C`` the camera centres."""

    R: np.ndarray        # (N, 3, 3)
    C: np.ndarray        # (N, 3)
    X: np.ndarray        # (P, 3)
    K: np.ndarray        # (N, 4) fx fy cx cy
    cam: np.ndarray      # (M,) frame of each observation
    pt: np.ndarray       # (M,) point of each observation
    uv: np.ndarray       # (M, 2)
    R0: np.ndarray       # recorded poses
    C0: np.ndarray
    chain: np.ndarray    # (L, 2) neighbouring frames


class _Priors:
    """Whitened residuals and Jacobian of the two pose terms."""

    def __init__(self, p: Problem):
        ext = float(np.linalg.norm(p.C0 - p.C0.mean(0), axis=1).max()) or 1.0
        self.p = p
        self.motion_scale = MOTION_SCALE
        self.abs_r = np.radians(ABS_ROT_DEG)
        self.abs_t = ABS_POS_FRACTION * ext
        i, j = p.chain.T
        self.i, self.j = i, j
        self.d0 = np.einsum("nab,nb->na", p.R0[i], p.C0[j] - p.C0[i])
        self.Q0 = p.R0[j] @ p.R0[i].transpose(0, 2, 1)
        self.rel_t = REL_POS_FRACTION * ext + REL_POS_SHARE * np.linalg.norm(self.d0, axis=1)
        self.rel_r = np.radians(REL_ROT_DEG) + REL_ROT_SHARE * np.linalg.norm(_log(self.Q0), axis=1)

    def residuals(self, R, C) -> Tuple[np.ndarray, np.ndarray]:
        """(N, 6) absolute and (L, 6) motion residuals, rotation first."""
        p = self.p
        a = np.hstack([_log(R @ p.R0.transpose(0, 2, 1)) / self.abs_r, (C - p.C0) / self.abs_t])
        if not len(self.i):
            return a, np.zeros((0, 6))
        Q = R[self.j] @ R[self.i].transpose(0, 2, 1)
        rot = _log(Q @ self.Q0.transpose(0, 2, 1)) / self.rel_r[:, None]
        d = np.einsum("nab,nb->na", R[self.i], C[self.j] - C[self.i])
        return a, np.hstack([rot, (d - self.d0) / self.rel_t[:, None]])

    def normal(self, R, C) -> Tuple["object", np.ndarray]:
        """(H, g) of both terms over the 6N pose parameters."""
        from scipy.sparse import coo_matrix

        N = len(R)
        a, m = self.residuals(R, C)
        diag = np.tile(np.r_[np.full(3, 1 / self.abs_r**2), np.full(3, 1 / self.abs_t**2)], N)
        g = (a * np.r_[np.full(3, 1 / self.abs_r), np.full(3, 1 / self.abs_t)]).ravel()
        rows = [np.arange(6 * N)]
        cols = [np.arange(6 * N)]
        vals = [diag]
        if len(m):
            i, j = self.i, self.j
            L = len(i)
            J = np.zeros((L, 6, 12))      # frame i: rotation, centre; frame j: rotation, centre
            sr, st = 1 / self.rel_r[:, None, None], 1 / self.rel_t[:, None, None]
            d = np.einsum("nab,nb->na", R[i], C[j] - C[i])
            J[:, :3, 0:3] = -(R[j] @ R[i].transpose(0, 2, 1)) * sr
            J[:, :3, 6:9] = np.eye(3) * sr
            J[:, 3:, 0:3] = -skew(d) * st
            J[:, 3:, 3:6] = -R[i] * st
            J[:, 3:, 9:12] = R[i] * st
            w = 1 / (1 + (m**2).sum(1) / self.motion_scale**2)
            H = np.einsum("n,nab,nac->nbc", w, J, J)
            gg = np.einsum("n,nab,na->nb", w, J, m)
            idx = np.hstack([6 * i[:, None] + np.arange(6), 6 * j[:, None] + np.arange(6)])
            np.add.at(g, idx.ravel(), gg.ravel())
            rows.append(np.repeat(idx, 12, axis=1).ravel())
            cols.append(np.tile(idx, (1, 12)).ravel())
            vals.append(H.ravel())
        H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(6 * N, 6 * N)).tocsr()
        return H, g

    def cost(self, R, C) -> float:
        a, m = self.residuals(R, C)
        s = self.motion_scale**2
        return float((a**2).sum() + s * np.log1p((m**2).sum(1) / s).sum())


def _project(p: Problem, R, C, X):
    Xc = np.einsum("nab,nb->na", R[p.cam], X[p.pt] - C[p.cam])
    K = p.K[p.cam]
    z = np.where(Xc[:, 2] > 1e-6, Xc[:, 2], 1e-6)
    r = np.stack([K[:, 0] * Xc[:, 0] / z + K[:, 2], K[:, 1] * Xc[:, 1] / z + K[:, 3]], 1) - p.uv
    r[Xc[:, 2] <= 1e-6] = 1e4        # behind the camera: no useful gradient, (almost) no weight
    return Xc, z, r


def _photo_cost(r: np.ndarray) -> float:
    s = PIXEL_SCALE**2
    return float(s * np.log1p((r**2).sum(1) / s).sum())


def solve(p: Problem, iterations: int = 30, tolerance: float = 1e-5) -> dict:
    """Refines ``p.R``, ``p.C`` and ``p.X`` in place. Returns convergence facts."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.sparse import bsr_matrix, diags
    from scipy.sparse.linalg import spsolve

    N, P, M = len(p.R), len(p.X), len(p.cam)
    pri = _Priors(p)
    R, C, X = p.R.copy(), p.C.copy(), p.X.copy()
    Xc, z, r = _project(p, R, C, X)
    cost = _photo_cost(r) + pri.cost(R, C)
    median = float(np.median(np.linalg.norm(r, axis=1)))
    first, lam, done, steps = cost, 1e-4, False, 0
    indptr = np.arange(M + 1)
    for steps in range(1, iterations + 1):
        K = p.K[p.cam]
        Jp = np.zeros((M, 2, 3))
        Jp[:, 0, 0] = K[:, 0] / z
        Jp[:, 0, 2] = -K[:, 0] * Xc[:, 0] / z**2
        Jp[:, 1, 1] = K[:, 1] / z
        Jp[:, 1, 2] = -K[:, 1] * Xc[:, 1] / z**2
        w = 1 / (1 + (r**2).sum(1) / PIXEL_SCALE**2)
        w[Xc[:, 2] <= 1e-6] = 0
        sw = np.sqrt(w)
        JX = Jp @ R[p.cam]
        Jc = np.concatenate([-(Jp @ skew(Xc)), -JX], axis=2) * sw[:, None, None]
        JX = JX * sw[:, None, None]
        rw = r * sw[:, None]
        Ac = bsr_matrix((Jc, p.cam, indptr), shape=(2 * M, 6 * N))
        Ax = bsr_matrix((JX, p.pt, indptr), shape=(2 * M, 3 * P))
        Hp, gp = pri.normal(R, C)
        Hcc = (Ac.T @ Ac).tocsr() + Hp
        gc = Ac.T @ rw.ravel() + gp
        gx = (Ax.T @ rw.ravel()).reshape(P, 3)
        blocks = np.einsum("nab,nac->nbc", JX, JX).reshape(M, 9)
        Hxx = np.stack([np.bincount(p.pt, blocks[:, k], minlength=P) for k in range(9)], 1).reshape(P, 3, 3)
        E = (Ac.T @ Ax).tobsr((6, 3))
        dc = Hcc.diagonal()
        improved = False
        for _ in range(8):
            dx = np.einsum("naa->na", Hxx)
            V = Hxx + np.eye(3) * (lam * dx + 1e-9 * (dx.max() or 1.0))[:, None, :]
            Vi = np.linalg.inv(V)
            EV = E @ bsr_matrix((Vi, np.arange(P), np.arange(P + 1)), shape=(3 * P, 3 * P))
            S = Hcc + diags(lam * dc) - (EV @ E.T)
            b = -(gc - EV @ gx.ravel())
            if N <= MAX_DENSE_FRAMES:
                S = S.toarray()
                try:
                    step = cho_solve(cho_factor((S + S.T) / 2, check_finite=False), b, check_finite=False)
                except np.linalg.LinAlgError:
                    lam = max(lam, 1e-8) * 10
                    continue
            else:
                step = spsolve(S.tocsc(), b)
            sx = -np.einsum("nab,nb->na", Vi, gx + (E.T @ step).reshape(P, 3))
            step = step.reshape(N, 6)
            R1, C1, X1 = _exp(step[:, :3]) @ R, C + step[:, 3:], X + sx
            Xc1, z1, r1 = _project(p, R1, C1, X1)
            c1 = _photo_cost(r1) + pri.cost(R1, C1)
            if np.isfinite(c1) and c1 < cost:
                improved = True
                break
            lam = max(lam, 1e-8) * 10
        if not improved:
            done = True
            break
        gain = (cost - c1) / cost
        R, C, X, Xc, z, r, cost = R1, C1, X1, Xc1, z1, r1, c1
        lam = max(lam / 10, 1e-9)
        if gain < tolerance:
            done = True
            break
    p.R, p.C, p.X = R, C, X
    return {"iterations": steps, "converged": done, "costBefore": first, "costAfter": cost,
            "medianErrorBefore": median, "medianErrorAfter": float(np.median(np.linalg.norm(r, axis=1)))}


class _Epipolar:
    """Distance (px) of matches to their epipolar lines (Sampson), as a function of the poses alone."""

    def __init__(self, i, j, f1, f2, k1, k2):
        self.i, self.j, self.f1, self.f2, self.k1, self.k2 = i, j, f1, f2, k1, k2    # rays with z = 1; (fx, fy)

    def evaluate(self, R, C, jacobian: bool = False):
        R1, R2 = R[self.i], R[self.j]
        a, b = np.einsum("nba,nb->na", R1, self.f1), np.einsum("nba,nb->na", R2, self.f2)
        t = C[self.j] - C[self.i]
        n = np.cross(a, b)
        l1 = np.einsum("nab,nb->na", R1, np.cross(b, t))      # epipolar lines, in each camera's frame
        l2 = np.einsum("nab,nb->na", R2, np.cross(t, a))
        s = np.sqrt(((l1[:, :2] / self.k1) ** 2).sum(1) + ((l2[:, :2] / self.k2) ** 2).sum(1)) + 1e-12
        r = (t * n).sum(1) / s
        if not jacobian:
            return r
        # s is held fixed, except that the distance doesn't depend on the baseline's length: without taking that part
        # out, every step would pull the two cameras together and shrink the whole path.
        g = n - t * ((t * n).sum(1) / np.maximum((t * t).sum(1), 1e-18))[:, None]
        J = np.hstack([np.cross(l1, self.f1), -g, np.cross(l2, self.f2), g]) / s[:, None]
        return r, J


def align_to_matches(names: Sequence[str], priors: dict, intrinsics: np.ndarray, pairs, iterations: int = 15) -> Tuple[Dict[str, np.ndarray], dict]:
    """Poses (camera-to-world by name) that agree with the photo matches and stay held to ``priors``.
    ``pairs``: (frame, frame, uv (M, 2), uv (M, 2)) with indices into ``names``; ``intrinsics``: (N, 4)."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve

    c2w = np.stack([np.asarray(priors[n].c2w, float) for n in names])
    R, C = c2w[:, :3, :3].transpose(0, 2, 1), c2w[:, :3, 3].copy()
    p = Problem(R=R, C=C, X=None, K=intrinsics, cam=None, pt=None, uv=None, R0=R.copy(), C0=C.copy(),
                chain=_chain(names, priors))
    ext = float(np.linalg.norm(C - C.mean(0), axis=1).max())
    rng = np.random.default_rng(0)
    ii, jj, u1, u2 = [], [], [], []
    for i, j, u, v in pairs:
        if not len(u) or np.linalg.norm(C[i] - C[j]) <= ALIGN_MIN_BASELINE * ext:
            continue
        pick = np.sort(rng.permutation(len(u))[:ALIGN_MATCHES])
        ii.append(np.full(len(pick), i)); jj.append(np.full(len(pick), j)); u1.append(u[pick]); u2.append(v[pick])
    out = {n: c2w[k] for k, n in enumerate(names)}
    if not ii:
        return out, {"matches": 0}
    i, j = np.concatenate(ii), np.concatenate(jj)
    K = np.asarray(intrinsics, float)
    ray = lambda u, k: np.column_stack([(u - K[k, 2:]) / K[k, :2], np.ones(len(u))])
    ep = _Epipolar(i, j, ray(np.concatenate(u1).astype(float), i), ray(np.concatenate(u2).astype(float), j), K[i, :2], K[j, :2])
    M, N = len(i), len(names)
    cols = np.hstack([6 * i[:, None] + np.arange(6), 6 * j[:, None] + np.arange(6)]).ravel()
    ptr = np.arange(M + 1) * 12
    pri = _Priors(p)
    before = float(np.median(np.abs(ep.evaluate(R, C))))
    steps = 0
    for scale in ALIGN_SCALES:
        # the motion term tightens with the photo term: matches may first pull a run of frames off the recorded path
        pri.motion_scale = MOTION_SCALE * scale
        # a match is believed to within ``scale`` pixels: with full weight at the tolerant scales, wrong matches bent the
        # ambulance capture by up to 65 cm, differently for every subset of the matches
        total = lambda r, R, C: float(np.log1p((r / scale) ** 2).sum()) + pri.cost(R, C)
        lam, cost = 1e-4, total(ep.evaluate(R, C), R, C)
        for _ in range(iterations):
            steps += 1
            r, J = ep.evaluate(R, C, jacobian=True)
            sw = 1 / np.sqrt(scale**2 + r**2)
            A = csr_matrix(((J * sw[:, None]).ravel(), cols, ptr), shape=(M, 6 * N))
            Hp, gp = pri.normal(R, C)
            H, g = (A.T @ A).tocsr() + Hp, A.T @ (r * sw) + gp
            better = False
            for _ in range(8):
                S = H + diags(lam * H.diagonal())
                step = cho_solve(cho_factor(S.toarray()), -g) if N <= MAX_DENSE_FRAMES else spsolve(S.tocsc(), -g)
                step = step.reshape(N, 6)
                R1, C1 = _exp(step[:, :3]) @ R, C + step[:, 3:]
                c1 = total(ep.evaluate(R1, C1), R1, C1)
                if np.isfinite(c1) and c1 < cost:
                    better = True
                    break
                lam = max(lam, 1e-8) * 10
            if not better:
                break
            gain, R, C, cost, lam = (cost - c1) / cost, R1, C1, c1, max(lam / 10, 1e-9)
            if gain < 1e-4:
                break
    for k, n in enumerate(names):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = R[k].T, C[k]
        out[n] = m
    return out, {"matches": M, "iterations": steps, "medianErrorBefore": before,
                 "medianErrorAfter": float(np.median(np.abs(ep.evaluate(R, C))))}


def _order(names: Sequence[str], priors: dict) -> List[int]:
    """Frames in capture order: by timestamp when every frame has one, else by name."""
    ts = [getattr(priors[n], "timestamp", None) for n in names]
    if all(t is not None for t in ts):
        return sorted(range(len(names)), key=lambda k: (ts[k], names[k]))
    return sorted(range(len(names)), key=lambda k: names[k])


def _chain(names: Sequence[str], priors: dict) -> np.ndarray:
    """(L, 2) neighbouring frames of one recording. Between two recordings (a scan continued later) the phone
    relocalised, so there is no recorded motion to hold them to."""
    order = _order(names, priors)
    part = [getattr(priors[n], "session", 0) for n in names]
    return np.array([(a, b) for a, b in zip(order[:-1], order[1:]) if part[a] == part[b]], np.int64).reshape(-1, 2)


def adjust(rec: Reconstruction, priors: dict, iterations: int = 30) -> dict:
    """Refine the poses and points of ``rec`` (triangulated in the priors' frame) in place, held to ``priors``.
    Only images with a prior take part. Returns :func:`solve`'s facts plus the observations of every frame."""
    ims = [im for im in sorted(rec.images.values(), key=lambda i: i.id) if im.name in priors]
    pids = np.array(sorted(rec.points3D), np.int64)
    obs: Dict[str, int] = {im.name: 0 for im in ims}
    if not ims or not len(pids):
        return {"iterations": 0, "converged": True, "observations": obs}
    cam, pt, uv = [], [], []
    for k, im in enumerate(ims):
        ids = np.asarray(im.point3D_ids, np.int64)
        where = np.searchsorted(pids, ids)
        ok = (ids >= 0) & (where < len(pids))
        ok[ok] = pids[where[ok]] == ids[ok]
        obs[im.name] = int(ok.sum())
        cam.append(np.full(int(ok.sum()), k)); pt.append(where[ok]); uv.append(np.asarray(im.xys, float)[ok])
    cam_i, pt_i = np.concatenate(cam), np.concatenate(pt)
    if not len(cam_i):
        return {"iterations": 0, "converged": True, "observations": obs}
    used, pt_i = np.unique(pt_i, return_inverse=True)
    c2w = np.stack([im.c2w() for im in ims])
    rec0 = np.stack([np.asarray(priors[im.name].c2w, float) for im in ims])
    p = Problem(R=c2w[:, :3, :3].transpose(0, 2, 1), C=c2w[:, :3, 3],
                X=np.stack([rec.points3D[int(i)].xyz for i in pids[used]]).astype(float),
                K=np.array([rec.cameras[im.camera_id].pinhole() for im in ims], float),
                cam=cam_i, pt=pt_i.ravel(), uv=np.concatenate(uv),
                R0=rec0[:, :3, :3].transpose(0, 2, 1), C0=rec0[:, :3, 3],
                chain=_chain([im.name for im in ims], priors))
    info = solve(p, iterations)
    for k, im in enumerate(ims):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = p.R[k].T, p.C[k]
        im.set_c2w(m)
    _, _, r = _project(p, p.R, p.C, p.X)
    err = np.bincount(p.pt, np.linalg.norm(r, axis=1), minlength=len(used)) / np.bincount(p.pt, minlength=len(used))
    for k, i in enumerate(pids[used]):
        q = rec.points3D[int(i)]
        q.xyz, q.error = p.X[k], float(err[k])
    info["observations"] = obs
    return info


def drop_bad_points(rec: Reconstruction, max_error: float = 4.0) -> int:
    """Remove points whose mean reprojection error exceeds ``max_error`` px: the robust loss leaves wrong matches
    where they are instead of bending the cameras to them. Returns how many went."""
    bad = {i for i, q in rec.points3D.items() if q.error > max_error}
    if bad:
        ids = np.fromiter(bad, np.int64)
        for im in rec.images.values():
            im.point3D_ids = np.where(np.isin(im.point3D_ids, ids), -1, im.point3D_ids)
        for i in bad:
            del rec.points3D[i]
    return len(bad)
