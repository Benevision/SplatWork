"""Real size of a rig solve from the distance between its lenses (ROADMAP Q14)."""
import sqlite3

import numpy as np
import pytest

from splatprep.colmap_model import Camera, Image, Point3D, Reconstruction
from splatprep.geometry import rotmat_to_qvec
from splatprep.rig import parse_rig
from splatprep.rig_scale import fit_size, measure


def small_turn(deg, axis):
    a = np.radians(deg) * np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + K + K @ K / 2


T = np.array([0.0192, 0.0, 0.0012])          # the wide lens as the ultra-wide sees it


@pytest.mark.parametrize("size", [0.01, 1.0, 100.0])
def test_size_is_found_whatever_the_solve_made_of_it(size):
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(-1, 1, 3000), rng.uniform(-0.8, 0.8, 3000), np.ones(3000)] * rng.uniform(0.6, 5, 3000)[:, None]
    f = 640.0
    P = X @ small_turn(0.15, [1, 2, 0]).T + T                       # the factory angle is 0.15 degrees off
    y = 1.02 * P[:, :2] / P[:, 2:] + rng.normal(0, 0.7 / f, (3000, 2))     # its focal length 2 %
    y[:300] += rng.normal(0, 30 / f, (300, 2))                      # a tenth of the matches are wrong
    m = fit_size(X / size, y, np.eye(3), T, f, start=2.0 / np.median(X[:, 2] / size))
    assert m["factor"] == pytest.approx(size, rel=0.03) and m["error"] < 0.1


def test_a_flat_distant_scene_does_not_claim_a_size():
    """30 m away the lenses see the same picture: the error must say so."""
    rng = np.random.default_rng(2)
    X = np.c_[rng.uniform(-30, 30, (2000, 2)), np.full(2000, 30.0)]
    P = X + T
    y = P[:, :2] / P[:, 2:] + rng.normal(0, 1 / 640, (2000, 2))
    m = fit_size(X, y, np.eye(3), T, 640.0)
    assert m is None or m["error"] > 0.1


def test_measure_reads_a_solve_and_its_database(tmp_path):
    rng = np.random.default_rng(3)
    size, rec = 7.0, Reconstruction()
    for c, f in ((1, 1100.0), (2, 640.0)):
        rec.cameras[c] = Camera(c, "PINHOLE", 1600, 1200, np.array([f, f, 800.0, 600.0]))
    X = np.c_[rng.uniform(-1, 1, (400, 2)), rng.uniform(1.5, 4, 400)]                  # metres
    frames, db = {}, tmp_path / "d.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    for k in range(2):
        for s in range(2):
            i = 2 * k + s + 1
            at = np.array([0.3 * k, 0, 0]) + (-T if s else 0)                          # lens centre in metres
            f = rec.cameras[s + 1].params[0]
            uv = f * (X - at)[:, :2] / (X - at)[:, 2:] + [800, 600]
            # the solve is 7 times too small and, as COLMAP does, keeps the lenses their metres apart
            at_solve = np.array([0.3 * k, 0, 0]) / size + (-T if s else 0)
            rec.images[i] = Image(i, rotmat_to_qvec(np.eye(3)), -at_solve, s + 1, f"s{s:02d}/{k:06d}.jpg", uv, np.arange(400))
            frames[f"s{s:02d}/{k:06d}.jpg"] = (k, s)
            con.execute("INSERT INTO keypoints VALUES (?,?,?,?)", (i, 400, 2, uv.astype(np.float32).tobytes()))
        m = np.stack([np.arange(400)] * 2, 1).astype(np.uint32)
        con.execute("INSERT INTO two_view_geometries VALUES (?,?,?,?)", ((2 * k + 1) * 2147483647 + 2 * k + 2, 400, 2, m.tobytes()))
    con.commit()
    con.close()
    for p in range(400):
        rec.points3D[p] = Point3D(p, X[p] / size, np.zeros(3, np.uint8), 0.0, np.arange(1, 5), np.full(4, p))
    rig = {0: (np.eye(3), np.zeros(3)), 1: (np.eye(3), -T)}
    assert measure(rec, db, frames, rig)["factor"] == pytest.approx(size, rel=0.01)
    # points only one frame saw take their depth from the lenses themselves: nothing to measure
    for p in rec.points3D.values():
        p.image_ids = np.array([1, 2])
    assert measure(rec, db, frames, rig) is None


def test_factory_lens_values_reach_the_layout():
    I = np.eye(3).tolist()
    groups = [{f"{k}_w.jpg": {"R": I, "t": [0, 0, 0], "K": [1100 + k, 1100 + k, 800, 600]},
               f"{k}_u.jpg": {"R": I, "t": [-0.019, 0, 0], "K": [640, 640, 798, 601]}} for k in range(3)]
    lay = parse_rig({"rig": {"kind": "multiview", "groups": groups}}, [n for g in groups for n in g])
    assert lay.num_sensors == 2 and lay.lenses == {0: [1101, 1101, 800, 600], 1: [640, 640, 798, 601]}
