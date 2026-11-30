"""3D wire geometry between attachment points using a true catenary.

Model: straight chord between supports + level-span catenary dip
a*(cosh(x/a) - cosh(L/2a)), with `a` solved so mid-span sag (vertical,
from the chord) equals sag_ratio*L. Exact for level spans; for inclined
spans it is the standard "sag from chord" approximation (error << the
metre-level map uncertainty for slopes under ~15%).
"""
import numpy as np
from scipy.optimize import brentq


def _catenary_a_for_sag(L, sag):
    """Level-span parameter a such that a*(cosh(L/2a)-1) = sag."""
    if sag <= 0:
        return np.inf
    f = lambda a: a * (np.cosh(L / (2 * a)) - 1) - sag
    lo = L / 2 / 700.0          # keeps cosh in range
    hi = 1e9
    return brentq(f, max(lo, 1e-6), hi, xtol=1e-9, maxiter=500)


def span_points(p0, p1, sag_ratio=0.03, spacing=0.5):
    """Sample a wire between 3D points p0, p1 (ENU, metres).

    sag_ratio: mid-span sag as fraction of horizontal span length.
    Returns (N,3) points including both endpoints.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1[:2] - p0[:2]
    L = float(np.hypot(*d))
    n = max(int(np.ceil(L / spacing)), 2)
    t = np.linspace(0.0, 1.0, n + 1)
    xy = p0[:2] + t[:, None] * d
    chord_z = p0[2] + t * (p1[2] - p0[2])
    sag = sag_ratio * L
    if L < 1e-6 or sag <= 0:
        return np.column_stack([xy, chord_z])
    a = _catenary_a_for_sag(L, sag)
    # Level-span dip profile, zero at both ends, -sag at the middle.
    x = t * L - L / 2
    dip = a * (np.cosh(x / a) - np.cosh(L / (2 * a)))
    return np.column_stack([xy, chord_z + dip])


def line_points(supports_enu, sag_ratio=0.03, spacing=0.5):
    """Concatenate spans for a polyline of support (pole-top) points."""
    pts = [span_points(supports_enu[i], supports_enu[i + 1], sag_ratio, spacing)
           for i in range(len(supports_enu) - 1)]
    out = [pts[0]] + [p[1:] for p in pts[1:]]
    return np.vstack(out)
