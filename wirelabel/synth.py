"""Synthetic scenes with exact ground truth, for validating the labeller.

Rendering is deliberately simple but keeps the physics that matters for
wire visibility: sub-pixel wire width (coverage), optical blur, sensor noise,
and line-like ground distractors (field edges, roads).
"""
import numpy as np
from scipy.ndimage import gaussian_filter
import cv2

from .camera import Camera, Intrinsics, Pose
from .labels import PowerLine, conductor_curves


def make_line(rng, start_xy, heading_deg, n_poles, spacing, height, jitter=0.15,
              sag=0.03, conductors=((0.0, 0.0),), kind="line"):
    pts = []
    xy = np.array(start_xy, float)
    hd = np.radians(heading_deg)
    for i in range(n_poles):
        pts.append([xy[0], xy[1], height + rng.normal(0, 0.3)])
        hd += rng.normal(0, jitter)
        step = spacing * rng.uniform(0.85, 1.15)
        xy = xy + step * np.array([np.sin(hd), np.cos(hd)])
    return PowerLine(np.array(pts), sag, list(conductors), kind)


def render_background(K: Intrinsics, cam: Camera, rng):
    h, w = K.height, K.width
    # horizon row from a far point straight ahead at camera height
    far = cam.t + 1e5 * np.array([np.sin(np.radians(cam.pose.yaw)),
                                  np.cos(np.radians(cam.pose.yaw)), 0.0])
    far[2] = 0.0
    uv, _, ok = cam.project(far[None])
    hz = uv[0, 1] if ok[0] else -1
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = 0.65 + 0.25 * (1 - np.clip(yy / max(hz, 1), 0, 1))
    tex = gaussian_filter(rng.normal(0, 1, (h, w)).astype(np.float32), 6) * 0.25
    tex += gaussian_filter(rng.normal(0, 1, (h, w)).astype(np.float32), 30) * 1.2
    ground = 0.42 + 0.08 * tex
    img = np.where(yy < hz, sky, ground).astype(np.float32)
    # distractors: straight ground edges (field boundaries / roads)
    gmask = (yy >= hz + 3).astype(np.uint8)
    for _ in range(rng.integers(4, 10)):
        p1 = (int(rng.uniform(0, w)), int(rng.uniform(max(hz, 0), h)))
        p2 = (int(rng.uniform(0, w)), int(rng.uniform(max(hz, 0), h)))
        val = float(rng.choice([0.25, 0.6]))
        tmp = img.copy()
        cv2.line(tmp, p1, p2, val, int(rng.integers(1, 4)), cv2.LINE_AA)
        img = np.where(gmask > 0, tmp, img)
    return img, hz


def splat_wires(img, cam, lines, diameter_m, color=0.12):
    """Area-coverage rendering of thin conductors. Returns image and the
    exact GT centreline polylines (uv, range) per conductor-span."""
    h, w = img.shape
    cov = np.zeros_like(img)
    gt = []
    for line in lines:
        for _, curves, _ in conductor_curves(line, spacing=0.25):
            for c in curves:
                uv, r, ok = cam.project(c)
                if ok.sum() < 2:
                    continue
                uv, r = uv[ok], r[ok]
                gt.append((uv, r))
                seg = np.linalg.norm(np.diff(uv, axis=0), axis=1)
                n = np.maximum(np.ceil(seg / 0.25).astype(int), 1)
                t = np.concatenate([np.linspace(0, 1, k, endpoint=False) for k in n])
                i0 = np.concatenate([np.full(k, j) for j, k in enumerate(n)])
                p = uv[i0] + (uv[i0 + 1] - uv[i0]) * t[:, None]
                rr = r[i0] + (r[i0 + 1] - r[i0]) * t
                width_px = diameter_m * cam.K.fx / rr
                dl = np.repeat(seg / n, n)             # path length per splat
                wgt = width_px * dl                    # covered area (px^2)
                x0, y0 = np.floor(p[:, 0]).astype(int), np.floor(p[:, 1]).astype(int)
                fx, fy = p[:, 0] - x0, p[:, 1] - y0
                for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                                   (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                    x, y = x0 + dx, y0 + dy
                    m = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    np.add.at(cov, (y[m], x[m]), (wgt * ww)[m])
    cov = np.clip(cov, 0, 1)
    return img * (1 - cov) + color * cov, gt


def render_scene(seed, K=None, diameter_m=0.025, noise=0.012, blur=0.6,
                 range_m=(150.0, 1200.0)):
    """Lines cross the view at forward distances drawn from `range_m`.
    The lens alternates between 40 deg and 15 deg HFOV unless K is given."""
    rng = np.random.default_rng(seed)
    if K is None:
        K = Intrinsics.from_hfov(1920, 1080, 40.0 if seed % 2 == 0 else 15.0)
    alt = rng.uniform(60, 200)
    yaw = rng.uniform(-10, 10)
    D0 = rng.uniform(*range_m)
    vfov_half = np.degrees(np.arctan(K.height / 2 / K.fy))
    pitch = -np.degrees(np.arctan((alt - 15) / D0)) + rng.uniform(-0.4, 0.4) * vfov_half
    pose = Pose(np.array([0.0, 0.0, alt]), yaw=yaw, pitch=pitch, roll=rng.uniform(-6, 6))
    cam = Camera(K, pose)
    fwd = np.array([np.sin(np.radians(yaw)), np.cos(np.radians(yaw))])
    right = np.array([fwd[1], -fwd[0]])
    lines = []
    for _ in range(rng.integers(1, 4)):
        kind = rng.choice(["minor", "tower"])
        D = float(np.clip(D0 * rng.uniform(0.7, 1.4), range_m[0], range_m[1] * 1.4))
        cross = rng.uniform(-35, 35)                      # angle vs. perpendicular
        hd = np.degrees(np.arctan2(right[0], right[1])) + cross
        hd_r = np.radians(hd)
        dirv = np.array([np.sin(hd_r), np.cos(hd_r)])
        length = 2.4 * D * np.tan(np.radians(0.5 * np.degrees(2 * np.arctan(K.width / 2 / K.fx)))) + 400
        start = D * fwd - 0.5 * length * dirv
        if kind == "tower":
            n = int(length / 330) + 2
            ln = make_line(rng, start, hd, n, 330, 25.0, jitter=0.03, sag=0.035,
                           conductors=[(-4.0, 0.0), (0.0, 3.0), (4.0, 0.0)], kind="tower")
        else:
            n = int(length / 80) + 2
            ln = make_line(rng, start, hd, n, 80, 9.0, jitter=0.01, sag=0.02,
                           conductors=[(-0.6, 0.0), (0.6, 0.0)], kind="minor")
        ln.line_id = f"{kind}{len(lines)}"
        lines.append(ln)
    img, hz = render_background(K, cam, rng)
    img, gt = splat_wires(img, cam, lines, diameter_m)
    img = gaussian_filter(img, blur)
    img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    img8 = np.clip(img * 255, 0, 255).astype(np.uint8)
    return {"image": img8, "cam": cam, "lines": lines, "gt": gt, "K": K, "rng": rng,
            "diameter_m": diameter_m}


def perturb(scene, rng, map_pos=3.0, h_sigma=2.0, sag_sigma=0.008, cam_pos=3.0, att=0.5):
    """Corrupt map & pose with the error magnitudes expected from OSM + GNSS/AHRS."""
    lines = []
    for ln in scene["lines"]:
        S = ln.supports_enu.copy()
        S[:, :2] += rng.normal(0, map_pos, (len(S), 2))
        S[:, 2] += rng.normal(0, h_sigma, len(S))
        lines.append(PowerLine(S, max(ln.sag_ratio + rng.normal(0, sag_sigma), 0.005),
                               ln.conductors, ln.kind))
    p = scene["cam"].pose
    pose = Pose(p.position_enu + rng.normal(0, cam_pos, 3), p.yaw + rng.normal(0, att),
                p.pitch + rng.normal(0, att), p.roll + rng.normal(0, att))
    return Camera(scene["K"], pose), lines
