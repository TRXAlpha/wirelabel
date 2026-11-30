"""Power-line geometry containers shared by labeller and aligner."""
from dataclasses import dataclass, field
import numpy as np

from .catenary import span_points


@dataclass
class PowerLine:
    supports_enu: np.ndarray                 # (K,3) attachment points (top of poles)
    sag_ratio: float = 0.03
    # conductor offsets from the centreline: (lateral m, vertical m)
    conductors: list = field(default_factory=lambda: [(0.0, 0.0)])
    kind: str = "line"
    line_id: str = ""


def conductor_curves(line: PowerLine, spacing=0.5):
    """Yield per span: list of (N,3) arrays (one per conductor) sampled at the
    same span parameter, plus span length."""
    S = np.asarray(line.supports_enu, float)
    for i in range(len(S) - 1):
        p0, p1 = S[i], S[i + 1]
        d = p1[:2] - p0[:2]
        L = float(np.hypot(*d))
        if L < 1e-3:
            continue
        lat = np.array([-d[1], d[0]]) / L     # horizontal left-normal
        curves = []
        for (lo, vo) in line.conductors:
            off = np.array([lat[0] * lo, lat[1] * lo, vo])
            curves.append(span_points(p0 + off, p1 + off, line.sag_ratio, spacing))
        yield i, curves, L


def sample_conductors(lines, cam, step_px=4.0, spacing=0.5):
    """3D conductor points (and 1 m tangents) roughly every `step_px` pixels
    in the image, restricted to points in front of the camera and in view."""
    h, w = cam.K.height, cam.K.width
    P, T = [], []
    for line in lines:
        for _, curves, _ in conductor_curves(line, spacing):
            for c in curves:
                uv, _, ok = cam.project(c)
                ok &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                if ok.sum() < 2:
                    continue
                tan = np.gradient(c, axis=0)
                tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12
                idx = np.where(ok)[0]
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(uv[idx], axis=0), axis=1))])
                keep = idx[np.unique(np.searchsorted(s, np.arange(0, s[-1] + 1e-9, step_px)).clip(0, len(idx) - 1))]
                P.append(c[keep]); T.append(tan[keep])
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(P), np.vstack(T)
