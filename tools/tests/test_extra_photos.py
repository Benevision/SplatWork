"""Ultra-wide photos added to a finished scan: placed among its solved photos without a recorded position."""
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from splatprep import extra_photos, pose_ba
from splatprep.priors import load_priors, load_unplaced
from test_pose_ba import N, P, look, scene

F, C = 700.0, (800.0, 600.0)
PAIR = 2147483647


def _solved():
    """The scan with its true poses, and the true points."""
    rec, _, true = scene(weak=())
    for k, c2w in enumerate(true):
        rec.images[k + 1].set_c2w(c2w)
    rng = np.random.default_rng(0)
    X = rng.uniform([-1, -0.7, -1], [1, 0.7, 1], (P, 3))
    for i, p in rec.points3D.items():
        p.xyz = X[i - 1]
    return rec, X


def _database(path, rec, X, stated, wrong=0.3, lost=()):
    """Extra photos from further back and other heights, matched with the scan; ``wrong`` of the matches are."""
    rng = np.random.default_rng(1)
    con = sqlite3.connect(str(path))
    con.executescript("""CREATE TABLE cameras (camera_id INTEGER, model INTEGER, width INTEGER, height INTEGER, params BLOB);
        CREATE TABLE images (image_id INTEGER, name TEXT, camera_id INTEGER);
        CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB);""")
    for im in rec.images.values():
        con.execute("INSERT INTO images VALUES (?,?,?)", (im.id, im.name, im.camera_id))
    truth, unplaced = {}, {}
    for k in range(8):
        a = -1.0 + 0.28 * k
        c2w = look(np.array([4.2 * np.sin(a), -0.5 + 0.15 * k, -4.2 * np.cos(a)]), np.array([0.1, 0, 0]))
        name, i = f"extra_{k:06d}.jpg", N + 1 + k
        Xc = (X - c2w[:3, 3]) @ c2w[:3, :3]
        uv = Xc[:, :2] / Xc[:, 2:] * F + C + rng.normal(0, 0.4, (P, 2))
        con.execute("INSERT INTO images VALUES (?,?,?)", (i, name, i))
        con.execute("INSERT INTO cameras VALUES (?,1,1600,1200,?)", (i, np.array([stated, stated, *C], float).tobytes()))
        con.execute("INSERT INTO keypoints VALUES (?,?,2,?)", (i, P, uv.astype(np.float32).tobytes()))
        for j in range(1, N + 1, 5):
            sees = np.flatnonzero(rec.images[j].point3D_ids >= 0)
            if k in lost:
                sees = sees[:2]
            m = np.column_stack([sees, sees])
            bad = rng.random(len(m)) < wrong
            m[bad, 1] = rng.integers(0, P, int(bad.sum()))
            con.execute("INSERT INTO two_view_geometries VALUES (?,?,2,?)", (j * PAIR + i, len(m), m.astype(np.uint32).tobytes()))
        truth[name] = c2w
        unplaced[name] = SimpleNamespace(intrinsics=np.array([stated, stated, *C]))
    con.commit(); con.close()
    return truth, unplaced


@pytest.mark.parametrize("off", [1.0, 1.04, 0.95])
def test_photos_are_placed_though_the_stated_focal_length_is_off(tmp_path, off):
    pytest.importorskip("cv2")
    rec, X = _solved()
    db = tmp_path / "database.db"
    truth, unplaced = _database(db, rec, X, F * off)
    given = {}

    def triangulate(poses):
        given.update(poses)
        return rec

    before = {im.name: im.c2w() for im in rec.images.values()}
    _, info = extra_photos.place(rec, db, unplaced, triangulate)
    assert info["placed"] == 8 and not info["notPlaced"]
    # a wrong focal length moves the camera along its view: 4 % off is 17 cm at this distance
    assert info["focalFactor"][0] == pytest.approx(1 / off, abs=0.004)
    for n, c2w in truth.items():
        assert np.linalg.norm(given[n].c2w[:3, 3] - c2w[:3, 3]) < 0.03
        assert Rotation.from_matrix(given[n].c2w[:3, :3].T @ c2w[:3, :3]).magnitude() < np.radians(0.3)
    for n, c2w in before.items():
        np.testing.assert_allclose(given[n].c2w, c2w)      # the scan itself stays put
    con = sqlite3.connect(str(db))
    f = np.frombuffer(con.execute("SELECT params FROM cameras WHERE camera_id = ?", (N + 1,)).fetchone()[0])[0]
    assert f == pytest.approx(F, rel=0.005)                # what the dataset is written with


def test_a_photo_without_matches_is_left_out(tmp_path):
    pytest.importorskip("cv2")
    rec, X = _solved()
    db = tmp_path / "database.db"
    _, unplaced = _database(db, rec, X, F, lost=(3,))
    _, info = extra_photos.place(rec, db, unplaced, lambda poses: rec)
    assert info["notPlaced"] == ["extra_000003.jpg"] and info["placed"] == 7


def test_lenses_are_told_apart_by_focal_length_and_size():
    u = {n: SimpleNamespace(intrinsics=np.array([f, f, *c])) for n, f, c in
         [("a", 980, C), ("b", 985, C), ("c", 1640, C), ("d", 1644, C), ("e", 980, (600.0, 800.0))]}
    g = extra_photos.lenses(u)
    assert g["a"] == g["b"] and g["c"] == g["d"] and len(set(g.values())) == 3


def test_pairs_cover_the_scan_and_the_added_photos():
    c2ws = {i: look(np.array([3 * np.sin(i / 20), 0, -3 * np.cos(i / 20)]), np.zeros(3)) for i in range(1, 301)}
    near = extra_photos.spread_frames(c2ws, 40)
    assert len(near) == 40 and max(np.diff(near)) < 60
    pairs = extra_photos.extra_pairs(c2ws, [301, 302], 40)
    assert (301, 302) in pairs and len(pairs) == 81 and all(a < b for a, b in pairs)


def test_manifests_with_added_photos_and_scans(tmp_path):
    eye = np.eye(4).T.ravel().tolist()
    man = {"format": "splatcapture", "frames": [{"image": "images/0.jpg", "cameraToWorld": eye, "intrinsics": [1, 1, 1, 1]},
                                               {"image": "images/1.jpg", "cameraToWorld": eye, "intrinsics": [1, 1, 1, 1], "session": 1}],
           "extraPhotos": [{"image": "extra/000000.jpg", "width": 4000, "height": 3000, "focal": 1600}]}
    p = tmp_path / "priors.json"
    p.write_text(json.dumps(man))
    assert [f.session for f in load_priors(p)] == [0, 1]
    u, = load_unplaced(p)
    assert u.c2w is None and list(u.intrinsics) == [1600, 1600, 2000, 1500]
    p.write_text(json.dumps({"format": "splatpriors", "convention": "opencv", "frames": [],
                             "unplaced": [{"image": "extra_000000.jpg", "intrinsics": [1600, 1600, 2000, 1500]}]}))
    assert load_unplaced(p)[0].image == "extra_000000.jpg"


def test_a_continued_scan_is_not_held_to_the_step_between_recordings():
    priors = {f"{k}.jpg": SimpleNamespace(timestamp=float(k), session=int(k >= 3)) for k in range(6)}
    names = sorted(priors)
    pairs = {tuple(sorted(p)) for p in pose_ba._chain(names, priors).tolist()}
    assert pairs == {(0, 1), (1, 2), (3, 4), (4, 5)}
