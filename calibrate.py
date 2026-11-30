"""Calibrate SUPPORT_THRESH: run the full corridor search on wire-free scenes
(same background, distractors and noise as synth, but no wires) using the
real projected corridors, and report quantiles of the accept statistic."""
import numpy as np
from wirelabel.synth import render_scene, render_background
from wirelabel.labels import conductor_curves, _sigma_px, _pieces, Uncertainty
from wirelabel.refine import ridge_response, refine_curve
from scipy.ndimage import gaussian_filter

vals = []
unc = Uncertainty()
for s in range(30):
    sc = render_scene(s)                       # geometry only; image rebuilt w/o wires
    rng = np.random.default_rng(777 + s)
    img, _ = render_background(sc["K"], sc["cam"], rng)
    img = gaussian_filter(img, 0.6) + rng.normal(0, 0.012, img.shape)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    ridge = ridge_response(img)
    cam = sc["cam"]
    h, w = img.shape
    for ln in sc["lines"]:
        for _, curves, L in conductor_curves(ln):
            proj = [cam.project(c) for c in curves]
            ok = np.all([p[2] for p in proj], axis=0)
            uv = proj[0][0]
            ok &= (uv[:, 0] > 0) & (uv[:, 0] < w) & (uv[:, 1] > 0) & (uv[:, 1] < h)
            for a, b in _pieces(ok):
                if b - a < 20:
                    continue
                hw = np.clip(unc.k_sigma * _sigma_px(cam, proj[0][1][a:b], L, unc),
                             unc.min_halfwidth_px, cam.K.fx * np.radians(unc.max_halfwidth_deg))
                res = refine_curve(ridge, [p[0][a:b] for p in proj], hw)
                vals.append(res["support"][res["inside"]])
v = np.concatenate(vals)
print("samples", len(v))
for q in [50, 90, 99, 99.9, 100]:
    print(f"q{q}: {np.percentile(v, q):.3f}")
