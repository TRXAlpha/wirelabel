"""End-to-end: power-line map + aircraft pose + image -> wire labels with range.

Outputs per frame
- mask    uint8  : 1 = wire pixel (verified by image ridge), 0 = background
- ignore  uint8  : 1 = do-not-train (map says wire, image could not confirm)
- range_m float32: metric distance camera->wire for labelled pixels, inf elsewhere
"""
from dataclasses import dataclass
import numpy as np

from .labels_geom import PowerLine, conductor_curves  # noqa: F401  (PowerLine re-exported)
from .camera import Camera
from .refine import ridge_response, refine_curve

# Accept threshold on the windowed, per-conductor-minimum path response.
# Chosen by a threshold sweep on synthetic scenes (eval_synth.py): precision
# was flat (~95%) from 1.0 to 2.5 because the comb-minimum and span-shape
# gates do most of the rejection; 1.0 keeps the most recall.
SUPPORT_THRESH = 1.0


@dataclass
class Uncertainty:
    map_pos_m: float = 3.0      # 1-sigma horizontal error of OSM pole positions
    support_h_m: float = 2.0    # 1-sigma error of attachment height (DEM + pole height)
    sag_ratio: float = 0.01     # 1-sigma error of sag ratio
    cam_pos_m: float = 3.0      # 1-sigma GNSS position error
    att_deg: float = 0.5        # 1-sigma attitude error (yaw/pitch/roll combined)
    att_after_align_deg: float = 0.05   # residual attitude sigma after a confident global fit
    k_sigma: float = 3.0
    min_halfwidth_px: float = 3.0
    max_halfwidth_deg: float = 3.0      # hard cap on corridor half-width (angle)


def _sigma_px(cam: Camera, rng, span_len, unc: Uncertainty, att_deg=None):
    att = unc.att_deg if att_deg is None else att_deg
    f = 0.5 * (cam.K.fx + cam.K.fy)
    lin = np.sqrt(unc.map_pos_m ** 2 + unc.support_h_m ** 2 + unc.cam_pos_m ** 2
                  + (unc.sag_ratio * span_len) ** 2)
    return np.sqrt((f * lin / np.maximum(rng, 1.0)) ** 2 + (f * np.radians(att)) ** 2)


def _pieces(valid):
    """Contiguous True runs as (start, stop) index pairs."""
    v = np.concatenate([[False], valid, [False]]).astype(np.int8)
    d = np.diff(v)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def rasterize(uv, rng, h, w, mask, range_map, value=1, thickness=0):
    """Draw a polyline with sub-pixel subdivision; range = min per pixel."""
    if len(uv) < 2:
        return
    seg = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    n = np.maximum(np.ceil(seg / 0.4).astype(int), 1)
    t = np.concatenate([np.linspace(0, 1, k, endpoint=False) for k in n] + [[1.0]])
    i0 = np.concatenate([np.full(k, j) for j, k in enumerate(n)] + [[len(uv) - 2]])
    i1 = i0 + 1
    p = uv[i0] + (uv[i1] - uv[i0]) * t[:, None]
    r = rng[i0] + (rng[i1] - rng[i0]) * t
    px = np.round(p).astype(int)
    for dy in range(-thickness, thickness + 1):
        for dx in range(-thickness, thickness + 1):
            x, y = px[:, 0] + dx, px[:, 1] + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            mask[y[ok], x[ok]] = value
            if range_map is not None:
                np.minimum.at(range_map, (y[ok], x[ok]), r[ok].astype(np.float32))


def label_frame(image_gray, cam: Camera, lines, unc: Uncertainty = None,
                support_thresh=None, min_piece_px=20.0, label_thickness=0,
                ignore_margin_px=3, resp=None, align=False, shape_tol_px=2.5,
                return_debug=False):
    unc = unc or Uncertainty()
    support_thresh = SUPPORT_THRESH if support_thresh is None else support_thresh
    h, w = image_gray.shape[:2]
    if resp is None:
        resp = ridge_response(image_gray)
    att = None
    align_info = None
    if align:
        from .align import estimate_attitude
        cam_a, align_info = estimate_attitude(resp, cam, lines, sigma_deg=unc.att_deg,
                                              k=unc.k_sigma)
        if align_info.get("ok"):
            cam, att = cam_a, unc.att_after_align_deg
    mask = np.zeros((h, w), np.uint8)
    ignore = np.zeros((h, w), np.uint8)
    range_m = np.full((h, w), np.inf, np.float32)
    debug = []
    for line in lines:
        for span_i, curves, L in conductor_curves(line):
            proj = [cam.project(c) for c in curves]
            valid = np.all([p[2] for p in proj], axis=0)
            uv0 = proj[0][0]
            margin = 200
            valid &= (uv0[:, 0] > -margin) & (uv0[:, 0] < w + margin) & \
                     (uv0[:, 1] > -margin) & (uv0[:, 1] < h + margin)
            for a, b in _pieces(valid):
                if b - a < 2:
                    continue
                uvs = [p[0][a:b] for p in proj]
                rngs = [p[1][a:b] for p in proj]
                if np.sum(np.linalg.norm(np.diff(uvs[0], axis=0), axis=1)) < min_piece_px:
                    continue
                hw = np.clip(unc.k_sigma * _sigma_px(cam, rngs[0], L, unc, att),
                             unc.min_halfwidth_px, cam.K.fx * np.radians(unc.max_halfwidth_deg))
                res = refine_curve(resp, uvs, hw)
                good = (res["support"] >= support_thresh) & res["inside"]
                # Physical consistency: within one span, map/pose/sag errors give
                # an image offset that is a smooth low-order function of the span
                # parameter. Paths that hop between distractors have kinks.
                t = np.linspace(0, 1, len(res["offset"]))
                coef = np.polyfit(t, res["offset"], deg=min(3, len(t) - 1))
                resid = np.abs(res["offset"] - np.polyval(coef, t))
                good &= resid <= shape_tol_px
                for c_uv, c_rng, c_ref in zip(uvs, rngs, res["conductors"]):
                    # whole corridor of the *prior* is ignore unless confirmed
                    for (s, e) in _pieces(~good):
                        rasterize(c_ref[s:e], c_rng[s:e], h, w, ignore, None, 1,
                                  thickness=ignore_margin_px)
                    for (s, e) in _pieces(good):
                        rasterize(c_ref[s:e], c_rng[s:e], h, w, mask, range_m, 1,
                                  thickness=label_thickness)
                        # band around a confirmed wire: ambiguous sub-pixel edges
                        tmp = np.zeros_like(ignore)
                        rasterize(c_ref[s:e], c_rng[s:e], h, w, tmp, None, 1,
                                  thickness=label_thickness + 1)
                        ignore |= tmp
                if return_debug:
                    debug.append({"line": line.line_id, "span": span_i, "prior": uvs,
                                  "refined": res["conductors"], "support": res["support"],
                                  "range": rngs[0], "halfwidth": hw})
    ignore[mask == 1] = 0
    out = {"mask": mask, "ignore": ignore, "range_m": range_m, "align": align_info,
           "camera": cam}
    if return_debug:
        out["debug"] = debug
    return out
