"""Bundle adjustment held to the recorded poses (ROADMAP Q6)."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from splatprep import pose_ba, prior_refine
from splatprep.colmap_model import Camera, Image, Point3D, Reconstruction, write_text_model

N, P = 40, 900
K = (1100.0, 1100.0, 800.0, 600.0)


def look(eye, at):
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([x, np.cross(z, x), z], 1), eye
    return m


def scene(drift_deg=1.0, drift_m=0.06, wrong=0.05, weak=(20,), seed=0):
    """An arc round a box of points. The recorded poses drift slowly; some matches are wrong; weak frames see few points."""
    rng = np.random.default_rng(seed)
    X = rng.uniform([-1, -0.7, -1], [1, 0.7, 1], (P, 3))
    t = np.linspace(-1.2, 1.2, N)
    true = [look(np.array([3 * np.sin(a), 0.3 * np.sin(3 * a), -3 * np.cos(a)]), np.zeros(3)) for a in t]
    priors, rec = {}, Reconstruction()
    seen = {i: ([], []) for i in range(P)}
    for k, c2w in enumerate(true):
        s = k / (N - 1) - 0.5
        m = np.eye(4)
        m[:3, :3] = Rotation.from_euler("y", 2 * drift_deg * s, degrees=True).as_matrix() @ c2w[:3, :3]
        m[:3, 3] = c2w[:3, 3] + 2 * drift_m * s * np.array([1, 0.2, 0.5])
        name = f"{k:06d}.jpg"
        priors[name] = SimpleNamespace(c2w=m, timestamp=float(k), intrinsics=K)
        Xc = (X - c2w[:3, 3]) @ c2w[:3, :3]
        uv = Xc[:, :2] / Xc[:, 2:] * K[0] + [K[2], K[3]] + rng.normal(0, 0.4, (P, 2))
        bad = rng.random(P) < wrong
        uv[bad] += rng.normal(0, 60, (int(bad.sum()), 2))
        sees = rng.random(P) < 0.5
        if k in weak:
            sees = np.zeros(P, bool); sees[rng.choice(P, 5, replace=False)] = True
        ids = np.where(sees, np.arange(1, P + 1), -1)
        rec.cameras[k + 1] = Camera(k + 1, "PINHOLE", 1600, 1200, np.array(K))
        im = Image(k + 1, np.array([1.0, 0, 0, 0]), np.zeros(3), k + 1, name, uv, ids)
        im.set_c2w(m)
        rec.images[k + 1] = im
        for i in np.flatnonzero(sees):
            seen[i][0].append(k + 1); seen[i][1].append(i)
    for i, (a, b) in seen.items():
        if len(a) >= 2:
            rec.points3D[i + 1] = Point3D(i + 1, X[i] + rng.normal(0, 0.03, 3), np.zeros(3), 1.0, np.array(a), np.array(b))
        else:
            for k in a:
                rec.images[k].point3D_ids[i] = -1
    return rec, priors, true


def errors(rec, true):
    """Pose errors after the best rigid + scale fit: (metres, degrees) per frame."""
    from splatprep.geometry import umeyama

    ims = sorted(rec.images.values(), key=lambda i: i.name)
    T = umeyama(np.stack([i.center() for i in ims]), np.stack([c[:3, 3] for c in true]))
    pos = np.linalg.norm(T.apply_points(np.stack([i.center() for i in ims])) - [c[:3, 3] for c in true], axis=1)
    rot = np.array([prior_refine._rot_deg(T.R @ i.c2w()[:3, :3], c[:3, :3]) for i, c in zip(ims, true)])
    return pos, rot


def test_drift_is_corrected_despite_wrong_matches():
    rec, priors, true = scene()
    before = errors(rec, true)
    info = pose_ba.adjust(rec, priors)
    pos, rot = errors(rec, true)
    strong = np.arange(N) != 20
    assert info["converged"]
    assert np.median(before[0]) > 0.01 and np.median(before[1]) > 0.2
    assert pos[strong].max() < 0.004 and rot[strong].max() < 0.1


def test_weak_frame_follows_its_neighbours():
    rec, priors, true = scene(wrong=0.3)
    before = errors(rec, true)
    info = pose_ba.adjust(rec, priors)
    pos, rot = errors(rec, true)
    assert info["observations"]["000020.jpg"] <= 5
    assert pos[20] < 0.015 and rot[20] < 0.2          # not thrown by its five (partly wrong) matches
    assert pos[20] <= before[0].max() and rot[20] <= before[1].max()


def test_stays_in_the_recorded_frame_and_scale():
    rec, priors, _ = scene(drift_deg=0, drift_m=0, wrong=0)
    pose_ba.adjust(rec, priors)
    for im in rec.images.values():
        assert np.linalg.norm(im.center() - priors[im.name].c2w[:3, 3]) < 0.004


def test_relocalisation_jump_does_not_bend_the_path():
    """ARKit jumps 25 cm halfway: the pair across the jump must give way, not the photos."""
    rec, priors, true = scene(drift_deg=0, drift_m=0, weak=())
    for im in rec.images.values():
        if im.id > N // 2:
            m = priors[im.name].c2w.copy(); m[:3, 3] += [0.25, 0, 0]
            priors[im.name].c2w = m; im.set_c2w(m)
    pose_ba.adjust(rec, priors, iterations=60)
    pos, _ = errors(rec, true)
    assert pos.max() < 0.02


def test_jacobian_of_the_pose_terms():
    rec, priors, _ = scene()
    ims = list(rec.images.values())
    rng = np.random.default_rng(1)
    R0 = np.stack([priors[i.name].c2w[:3, :3].T for i in ims]); C0 = np.stack([priors[i.name].c2w[:3, 3] for i in ims])
    p = pose_ba.Problem(R0, C0, np.zeros((1, 3)), np.zeros((N, 4)), None, None, None, R0, C0,
                        np.stack([np.arange(N - 1), np.arange(1, N)], 1))
    pri = pose_ba._Priors(p)
    R, C = pose_ba._exp(rng.normal(0, 1e-4, (N, 3))) @ R0, C0 + rng.normal(0, 1e-4, (N, 3))
    _, g = pri.normal(R, C)
    d = rng.normal(0, 1, (N, 6)); h = 1e-7
    f = lambda e: pri.cost(pose_ba._exp(e * d[:, :3]) @ R, C + e * d[:, 3:])
    assert (f(h) - f(-h)) / (2 * h) / 2 == pytest.approx(float(g @ d.ravel()), rel=1e-3)


def test_drop_bad_points_clears_their_observations():
    rec, _, _ = scene()
    rec.points3D[5].error = 9.0
    assert pose_ba.drop_bad_points(rec) == 1
    assert 5 not in rec.points3D and not any((im.point3D_ids == 5).any() for im in rec.images.values())


def _refine(monkeypatch, tmp_path, rec, priors):
    def write(db, poses, out):
        out.mkdir(parents=True)
        return len(poses)

    monkeypatch.setattr(prior_refine, "write_prior_model", write)
    monkeypatch.setattr(prior_refine, "_triangulate", lambda c, db, i, src, tri, log: write_text_model(rec, tri))
    monkeypatch.setattr(prior_refine, "pair_matches", lambda db, names: (np.tile(K, (len(names), 1)), []))
    said = []
    out, info = prior_refine.refine_poses("colmap", tmp_path / "db", tmp_path, priors, tmp_path / "w", tmp_path / "log", lambda f, m: said.append(m))
    return out, info, said[-1]


def test_refine_reports_moves(monkeypatch, tmp_path):
    rec, priors, _ = scene()
    _, info, said = _refine(monkeypatch, tmp_path, rec, priors)
    assert info["accepted"] and info["weakFrames"] == 1 and len(info["largestMoves"]) == 10
    assert "follow their neighbours" in said and "000020.jpg" in (tmp_path / "log").read_text()


def test_rejection_keeps_the_capture_poses_and_says_why(monkeypatch, tmp_path):
    rec, priors, _ = scene()
    monkeypatch.setattr(prior_refine, "MAX_MEDIAN_POS_FRACTION", 1e-9)
    out, info, said = _refine(monkeypatch, tmp_path, rec, priors)
    assert not info["accepted"] and "rejected" in said and "median move" in info["note"]
    for im in out.images.values():
        assert np.allclose(im.c2w(), priors[im.name].c2w, atol=1e-6)


def test_nearly_still_capture_is_not_rejected_or_tilted(monkeypatch, tmp_path):
    """A phone turned on the spot: its centres can't fix a rotation, so no Sim3 fit may be used."""
    from splatprep.runner import align_to_priors

    rec, priors, _ = scene(drift_deg=0.2, drift_m=0, weak=())
    rng = np.random.default_rng(3)
    for im in rec.images.values():        # same directions, all centres within millimetres, no usable parallax
        m = priors[im.name].c2w.copy(); m[:3, 3] = rng.normal(0, 0.002, 3)
        priors[im.name].c2w = m; im.set_c2w(m)
        im.point3D_ids[:] = -1
    rec.points3D.clear()
    out, info, _ = _refine(monkeypatch, tmp_path, rec, priors)
    before = out.c2w_by_name()
    al = align_to_priors(out, priors, fit=False)
    assert info["accepted"] and info["medianRotationChangeDeg"] < 0.01 and al["scale"] == 1.0
    assert all(np.allclose(before[n], m) for n, m in out.c2w_by_name().items())


def matches(rec, true, reach=6):
    """Photo matches between frames up to ``reach`` apart plus some revisits, straight from the observations."""
    ims = sorted(rec.images.values(), key=lambda i: i.name)
    out = []
    for i in range(N):
        for j in list(range(i + 1, min(i + reach, N))) + ([i + 12] if i + 12 < N else []):
            both = (ims[i].point3D_ids > 0) & (ims[j].point3D_ids > 0)
            out.append((i, j, ims[i].xys[both], ims[j].xys[both]))
    return [i.name for i in ims], np.tile(K, (N, 1)), out


def _spread(poses, names, true):
    """Pose errors after the best rigid + scale fit (frames that jumped shift the recorded frame a little)."""
    return errors(SimpleNamespace(images={n: SimpleNamespace(name=n, center=lambda m=poses[n]: m[:3, 3], c2w=lambda m=poses[n]: m)
                                          for n in names}), true)


def test_run_of_frames_after_a_tracking_jump_is_put_back():
    """Frames 18-26 sit 14 cm and 2 degrees off (ambulance capture, frames 388-396)."""
    rec, priors, true = scene(drift_deg=0, drift_m=0, weak=())
    names, k, pairs = matches(rec, true)
    off = Rotation.from_euler("y", 2, degrees=True).as_matrix()
    for f in range(18, 27):
        m = priors[names[f]].c2w.copy(); m[:3, :3] = off @ m[:3, :3]; m[:3, 3] += [0.14, 0, 0]
        priors[names[f]].c2w = m
    poses, info = pose_ba.align_to_matches(names, priors, k, pairs)
    pos, rot = _spread(poses, names, true)
    assert info["medianErrorAfter"] < 1
    assert pos.max() < 0.02 and rot.max() < 0.3


def test_alignment_ignores_wrong_matches_of_a_weak_frame():
    rec, priors, true = scene(drift_deg=0, drift_m=0, weak=())
    names, k, pairs = matches(rec, true)
    rng = np.random.default_rng(5)
    pairs = [(i, j, u[:8], v[:8] + rng.normal(0, 60, (8, 2))) if 20 in (i, j) else (i, j, u, v) for i, j, u, v in pairs]
    poses, _ = pose_ba.align_to_matches(names, priors, k, pairs)
    pos, rot = _spread(poses, names, true)
    assert pos.max() < 0.02 and rot.max() < 0.3


def test_alignment_without_matches_returns_the_recorded_poses():
    _, priors, _ = scene()
    poses, info = pose_ba.align_to_matches(sorted(priors), priors, np.tile(K, (N, 1)), [])
    assert info == {"matches": 0} and all(np.array_equal(poses[n], priors[n].c2w) for n in priors)


def test_jacobian_of_the_epipolar_term():
    rec, _, true = scene()
    names, k, pairs = matches(rec, true)
    i, j, u, v = pairs[3]
    ray = lambda x: np.column_stack([(x - k[0, 2:]) / k[0, :2], np.ones(len(x))])
    ep = pose_ba._Epipolar(np.full(len(u), i), np.full(len(u), j), ray(u), ray(v), k[:1, :2], k[:1, :2])
    c = np.stack(true); R, C = c[:, :3, :3].transpose(0, 2, 1), c[:, :3, 3]
    _, J = ep.evaluate(R, C, jacobian=True)
    good = np.abs(ep.evaluate(R, C)) < 2                 # the scale is held fixed, exact only near zero
    d = np.random.default_rng(2).normal(0, 1, (N, 6)); h = 1e-6
    f = lambda e: ep.evaluate(pose_ba._exp(e * d[:, :3]) @ R, C + e * d[:, 3:])
    want = ((f(h) - f(-h)) / (2 * h))[good]
    assert np.allclose(want, (J @ np.r_[d[i], d[j]])[good], rtol=0.03, atol=0.03 * np.abs(want).max())
