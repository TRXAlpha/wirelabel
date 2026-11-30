import numpy as np
import pytest

from wirelabel.geo import geodetic_to_ecef, LocalFrame
from wirelabel.catenary import span_points, line_points
from wirelabel.camera import Camera, Intrinsics, Pose


# ---------- geo ----------
def test_ecef_known_points():
    # equator / prime meridian
    np.testing.assert_allclose(geodetic_to_ecef(0, 0, 0), [6378137.0, 0, 0], atol=1e-6)
    # north pole: z = b = a(1-f)
    np.testing.assert_allclose(geodetic_to_ecef(90, 0, 0)[2], 6356752.314245, atol=1e-5)


def test_enu_axes_and_roundtrip():
    f = LocalFrame(45.27, 27.96, 20.0)          # Braila-ish
    e = f.to_enu(45.27, 27.96 + 0.001, 20.0)    # move east
    assert e[0] > 70 and abs(e[1]) < 0.01 and abs(e[2]) < 0.01
    n = f.to_enu(45.27 + 0.001, 27.96, 20.0)    # move north ~111 m
    assert abs(n[1] - 111.1) < 0.5 and abs(n[0]) < 1e-6
    u = f.to_enu(45.27, 27.96, 120.0)
    np.testing.assert_allclose(u, [0, 0, 100.0], atol=1e-6)
    lat, lon, h = f.from_enu(np.array([1234.5, -987.6, 55.0]))
    back = f.to_enu(lat, lon, h)
    np.testing.assert_allclose(back, [1234.5, -987.6, 55.0], atol=1e-4)


# ---------- catenary ----------
@pytest.mark.parametrize("L,ratio", [(50, 0.02), (300, 0.03), (1000, 0.05)])
def test_catenary_level_span(L, ratio):
    pts = span_points([0, 0, 20], [L, 0, 20], sag_ratio=ratio, spacing=0.25)
    np.testing.assert_allclose(pts[0], [0, 0, 20], atol=1e-9)
    np.testing.assert_allclose(pts[-1], [L, 0, 20], atol=1e-9)
    mid = pts[np.argmin(np.abs(pts[:, 0] - L / 2))]
    assert abs((20 - mid[2]) - ratio * L) < 1e-3 * L
    assert np.all(pts[:, 2] <= 20 + 1e-9)           # never above supports
    assert np.argmin(pts[:, 2]) in range(len(pts) // 2 - 2, len(pts) // 2 + 3)


def test_catenary_inclined_endpoints():
    pts = span_points([0, 0, 10], [200, 100, 40], sag_ratio=0.03)
    np.testing.assert_allclose(pts[0], [0, 0, 10], atol=1e-9)
    np.testing.assert_allclose(pts[-1], [200, 100, 40], atol=1e-9)


def test_line_points_no_duplicate_supports():
    S = np.array([[0, 0, 10], [100, 0, 10], [200, 0, 10]], float)
    p = line_points(S, spacing=1.0)
    assert len(p) == 201
    assert np.all(np.linalg.norm(np.diff(p, axis=0), axis=1) > 0)


# ---------- camera ----------
def _cam(yaw=0, pitch=0, roll=0, **mount):
    K = Intrinsics.from_hfov(1000, 800, 60)
    return Camera(K, Pose(np.zeros(3), yaw, pitch, roll, **mount))


def test_straight_ahead_hits_principal_point():
    cam = _cam(yaw=0)                    # heading north
    uv, r, ok = cam.project(np.array([[0, 100, 0]]))
    assert ok[0]
    np.testing.assert_allclose(uv[0], [cam.K.cx, cam.K.cy], atol=1e-9)
    assert abs(r[0] - 100) < 1e-9


def test_lateral_and_vertical_directions():
    cam = _cam(yaw=0)
    f = cam.K.fx
    uv, _, _ = cam.project(np.array([[1, 100, 0], [0, 100, 1]]))
    assert abs(uv[0, 0] - (cam.K.cx + f / 100)) < 1e-6      # east = right
    assert abs(uv[1, 1] - (cam.K.cy - f / 100)) < 1e-6      # up = image up


def test_heading_east():
    cam = _cam(yaw=90)
    uv, _, ok = cam.project(np.array([[100, 0, 0], [0, 100, 0]]))
    assert ok[0] and not ok[1]
    np.testing.assert_allclose(uv[0], [cam.K.cx, cam.K.cy], atol=1e-6)


def test_pitch_up_moves_scene_down():
    a, _, _ = _cam(pitch=0).project(np.array([[0, 100, 0]]))
    b, _, _ = _cam(pitch=5).project(np.array([[0, 100, 0]]))
    assert b[0, 1] > a[0, 1]
    expected = a[0, 1] + _cam().K.fy * np.tan(np.radians(5))
    assert abs(b[0, 1] - expected) < 1e-6


def test_roll_right_rotates_horizon():
    # right wing down: a point to the right on the horizon appears lower? No:
    # rolling right, the world rotates counter-clockwise in the image,
    # so a point right of centre moves UP.
    uv, _, _ = _cam(roll=10).project(np.array([[20, 100, 0]]))
    assert uv[0, 1] < _cam().K.cy


def test_mount_pitch_down_equals_body_pitch_down():
    p = np.array([[3, 100, -7]])
    a, _, _ = _cam(pitch=-4).project(p)
    b, _, _ = _cam(mount_pitch=-4).project(p)
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_behind_camera_invalid():
    _, _, ok = _cam().project(np.array([[0, -50, 0]]))
    assert not ok[0]


# ---------- viterbi ----------
def test_banded_viterbi_matches_bruteforce():
    from wirelabel.refine import viterbi_offsets
    rng = np.random.default_rng(0)
    for _ in range(20):
        n, m, J, sm = 12, 9, 2, 0.3
        sc = rng.normal(size=(n, m))
        sc[rng.random((n, m)) < 0.1] = -np.inf
        path = viterbi_offsets(sc, sm, J)
        # brute force DP with full matrix
        j = np.arange(m); dj = j[:, None] - j[None, :]
        tr = -sm * dj ** 2.0; tr[np.abs(dj) > J] = -np.inf
        acc = sc[0].copy()
        for i in range(1, n):
            acc = np.max(acc[:, None] + tr, axis=0) + sc[i]
        val = sc[0, path[0]] + sum(sc[i, path[i]] - sm * (path[i] - path[i - 1]) ** 2 for i in range(1, n))
        assert np.all(np.abs(np.diff(path)) <= J)
        assert np.isclose(val, acc.max()) or not np.isfinite(acc.max())
