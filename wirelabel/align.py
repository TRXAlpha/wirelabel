"""Frame-global attitude correction.

Attitude error (AHRS + boresight) is common to every wire in a frame and is
the dominant pixel error at range (0.5 deg ~ 23 px at f=2640). A road can be
parallel to one wire by chance, but not consistently to all spans/conductors
under one rigid camera rotation. So we solve for (d_yaw, d_pitch, d_roll)
maximising the summed orientation-gated ridge response along all projected
conductors, coarse-to-fine, then refine per-wire offsets in a narrow corridor.
"""
from dataclasses import replace
import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter, gaussian_filter

from .camera import Camera
from .labels_geom import sample_conductors


def _score(ridge_z, c2, s2, cam, pts, tan3d, clip_z=6.0, align_pow=4):
    uv, _, ok = cam.project(pts)
    uv2, _, ok2 = cam.project(pts + tan3d)
    d = uv2 - uv
    nrm = np.linalg.norm(d, axis=1) + 1e-12
    t = d / nrm[:, None]
    h, w = ridge_z.shape
    m = ok & ok2 & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    if m.sum() < 10:
        return 0.0, 0
    u, v = uv[m, 0], uv[m, 1]
    z = map_coordinates(ridge_z, [v, u], order=1)
    cc = map_coordinates(c2, [v, u], order=1)
    ss = map_coordinates(s2, [v, u], order=1)
    tt = t[m]
    al = np.clip(cc * (tt[:, 0] ** 2 - tt[:, 1] ** 2) + ss * 2 * tt[:, 0] * tt[:, 1], 0, 1) ** align_pow
    return float(np.mean(np.minimum(z, clip_z) * al)), int(m.sum())


def _with_delta(cam, dy, dp, dr):
    p = cam.pose
    return Camera(cam.K, replace(p, yaw=p.yaw + dy, pitch=p.pitch + dp, roll=p.roll + dr))


def _fit(ridge, cam, pts, tan3d, sigma_deg, k, coarse_step, fine_step, return_surface):
    f = cam.K.fx
    px_per_deg = f * np.pi / 180
    R = k * sigma_deg
    # coarse: blur/dilate response so the basin is wide
    coarse_step = coarse_step or max(4.0 / px_per_deg, 2 * R / 24)
    dil = int(np.ceil(coarse_step * px_per_deg)) | 1
    zc = maximum_filter(gaussian_filter(ridge.z, 1.0), size=dil)
    c2c = gaussian_filter(ridge.c2 * ridge.z, 2) / (gaussian_filter(ridge.z, 2) + 1e-6)
    s2c = gaussian_filter(ridge.s2 * ridge.z, 2) / (gaussian_filter(ridge.z, 2) + 1e-6)
    grid = np.arange(-R, R + 1e-9, coarse_step)
    roll_grid = np.arange(-R, R + 1e-9, max(coarse_step * 2, 2 * R / 10))
    surf = np.zeros((len(grid), len(grid), len(roll_grid)), np.float32)
    for a, dy in enumerate(grid):
        for b, dp in enumerate(grid):
            for c, dr in enumerate(roll_grid):
                surf[a, b, c], _ = _score(zc, c2c, s2c, _with_delta(cam, dy, dp, dr), pts, tan3d)
    # Gaussian prior on the correction (AHRS sigma)
    prior = -0.5 * ((grid[:, None, None] ** 2 + grid[None, :, None] ** 2
                     + roll_grid[None, None, :] ** 2) / sigma_deg ** 2)
    post = surf + 0.05 * prior
    a, b, c = np.unravel_index(np.argmax(post), post.shape)
    best = np.array([grid[a], grid[b], roll_grid[c]])
    conf = float((surf[a, b, c] - np.median(surf)) / (surf.std() + 1e-9))
    # fine: local coordinate descent on the sharp response
    cur, _ = _score(ridge.z, ridge.c2, ridge.s2, _with_delta(cam, *best), pts, tan3d)
    step = np.array([coarse_step, coarse_step, roll_grid[1] - roll_grid[0] if len(roll_grid) > 1 else 0.1])
    while np.any(step > fine_step):
        improved = False
        for i in range(3):
            for sgn in (-1, 1):
                cand = best.copy(); cand[i] += sgn * step[i]
                if np.abs(cand).max() > R:
                    continue
                sc, _ = _score(ridge.z, ridge.c2, ridge.s2, _with_delta(cam, *cand), pts, tan3d)
                if sc > cur:
                    cur, best, improved = sc, cand, True
        if not improved:
            step = step / 2
    base, _ = _score(ridge.z, ridge.c2, ridge.s2, cam, pts, tan3d)
    info = {"delta_deg": best.tolist(), "confidence": conf, "score": cur, "base_score": base,
            "n_points": len(pts)}
    if return_surface:
        info["surface"] = surf
    return best, info


def _split_spans(lines):
    """Two disjoint line sets: even spans vs odd spans of every line."""
    from .labels_geom import PowerLine
    a, b = [], []
    for ln in lines:
        S = ln.supports_enu
        for i in range(len(S) - 1):
            seg = PowerLine(S[i:i + 2], ln.sag_ratio, ln.conductors, ln.kind, ln.line_id)
            (a if i % 2 == 0 else b).append(seg)
    return a, b


def estimate_attitude(ridge, cam, lines, sigma_deg=0.5, k=3.0, coarse_step=None,
                      fine_step=0.01, min_points=150, agree_deg=None, min_gain=1.0,
                      return_surface=False):
    """Global attitude correction with a cross-validation gate.

    Fits on all spans, and separately on even and odd spans. Accept only if
    the two halves agree with each other and with the full fit within
    `agree_deg` (default: 2 px at this focal length), and the fit raises the
    mean gated response by at least `min_gain` z-units over the prior pose.
    Returns (camera, info); camera is unchanged when info['ok'] is False.
    """
    args = (sigma_deg, k, coarse_step, fine_step, False)
    pts, tan3d = sample_conductors(lines, cam, step_px=4.0)
    if len(pts) < 2 * min_points:
        return cam, {"ok": False, "reason": "too few wire samples in view", "n_points": len(pts)}
    la, lb = _split_spans(lines)
    pa, ta = sample_conductors(la, cam, step_px=4.0)
    pb, tb = sample_conductors(lb, cam, step_px=4.0)
    if len(pa) < min_points or len(pb) < min_points:
        return cam, {"ok": False, "reason": "too few samples for cross-check", "n_points": len(pts)}
    best, info = _fit(ridge, cam, pts, tan3d, sigma_deg, k, coarse_step, fine_step, return_surface)
    ba, _ = _fit(ridge, cam, pa, ta, *args)
    bb, _ = _fit(ridge, cam, pb, tb, *args)
    agree = agree_deg if agree_deg is not None else 2.0 / (cam.K.fx * np.pi / 180)
    # roll moves pixels less near the image centre: allow 3x tolerance on roll
    tol = np.array([agree, agree, 3 * agree])
    spread = np.max(np.abs(np.array([ba - bb, ba - best, bb - best])) / tol)
    gain = info["score"] - info["base_score"]
    info.update({"delta_even": ba.tolist(), "delta_odd": bb.tolist(),
                 "spread_rel": float(spread), "gain": float(gain)})
    info["ok"] = bool(spread <= 1.0 and gain >= min_gain)
    if not info["ok"]:
        info["reason"] = "halves disagree" if spread > 1.0 else "no score gain"
        return cam, info
    return _with_delta(cam, *best), info
