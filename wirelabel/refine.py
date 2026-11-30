"""Snap map-projected wire curves onto the thin ridges actually visible in the image.

Pose and map errors shift the projected curve smoothly, so we search a
per-sample normal offset o_i inside the uncertainty corridor and pick the
path maximising summed, orientation-gated ridge response minus a smoothness
penalty (Viterbi). Several conductors sampled at the same span parameter
share one offset (comb template). A path is accepted only where its windowed
mean response beats what the same search finds in pure noise.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter1d


@dataclass
class Ridge:
    z: np.ndarray      # noise-normalised ridge strength (>=0)
    c2: np.ndarray     # cos(2*theta) of line direction
    s2: np.ndarray     # sin(2*theta)


def estimate_noise(gray):
    """Immerkaer (1996) fast noise sigma estimate."""
    g = gray.astype(np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    from scipy.signal import convolve2d
    c = convolve2d(g, k, mode="valid")
    h, w = g.shape
    return float(np.sqrt(np.pi / 2) * np.abs(c).sum() / (6 * (w - 2) * (h - 2))) + 1e-9


def _hessian_ridge(g, sigmas, edge_alpha=0.0):
    best = None
    for s in sigmas:
        hxx = gaussian_filter(g, s, order=(0, 2)) * s * s
        hyy = gaussian_filter(g, s, order=(2, 0)) * s * s
        hxy = gaussian_filter(g, s, order=(1, 1)) * s * s
        tmp = np.sqrt((hxx - hyy) ** 2 + 4 * hxy ** 2)
        l1 = 0.5 * (hxx + hyy + tmp)
        l2 = 0.5 * (hxx + hyy - tmp)
        big = np.where(np.abs(l1) >= np.abs(l2), l1, l2)
        small = np.where(np.abs(l1) >= np.abs(l2), l2, l1)
        r = np.abs(big) - np.abs(small)
        if edge_alpha:
            # a line centre has ~zero gradient; a step edge does not
            gm = np.hypot(gaussian_filter(g, s, order=(0, 1)),
                          gaussian_filter(g, s, order=(1, 0))) * s
            r = r - edge_alpha * gm
        r = np.clip(r, 0, None)
        # normal direction = eigenvector of `big`; line direction is perpendicular.
        # Doubled-angle of the normal: (hxx-hyy, 2hxy)/tmp for the l1 eigvec.
        sign = np.where(np.abs(l1) >= np.abs(l2), 1.0, -1.0)
        c2n = sign * (hxx - hyy) / (tmp + 1e-12)
        s2n = sign * 2 * hxy / (tmp + 1e-12)
        if best is None:
            best = [r, -c2n, -s2n]          # line dir doubled-angle = -normal's
        else:
            m = r > best[0]
            best[0] = np.where(m, r, best[0])
            best[1] = np.where(m, -c2n, best[1])
            best[2] = np.where(m, -s2n, best[2])
    return best


_NOISE_CAL = {}


def _noise_stats(sigmas, edge_alpha, size=512, seed=123):
    key = (tuple(sigmas), edge_alpha)
    if key not in _NOISE_CAL:
        n = np.random.default_rng(seed).normal(0, 1, (size, size))
        r, _, _ = _hessian_ridge(n, sigmas, edge_alpha)
        r = r[16:-16, 16:-16]
        _NOISE_CAL[key] = (float(r.mean()), float(r.std()))
    return _NOISE_CAL[key]


def ridge_response(gray, sigmas=(0.8, 1.2, 1.8), edge_alpha=2.0):
    """Oriented thin-line response, both polarities, as a z-score relative to
    the response of pure sensor noise of the measured sigma."""
    g = gray.astype(np.float64)
    sn = estimate_noise(g)
    r, c2, s2 = _hessian_ridge(g / sn, sigmas, edge_alpha)   # unit-noise image
    mu, sd = _noise_stats(sigmas, edge_alpha)
    z = np.clip((r - mu) / sd, 0, None)
    return Ridge(z.astype(np.float32), c2.astype(np.float32), s2.astype(np.float32))


def _normals(uv):
    d = np.gradient(uv, axis=0)
    t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    return np.column_stack([-t[:, 1], t[:, 0]]), t


def resample_by_arclength(uv, step):
    seg = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    idx = np.unique(np.clip(np.searchsorted(s, np.arange(0, s[-1] + 1e-9, step)),
                            0, len(uv) - 1))
    if idx[-1] != len(uv) - 1:
        idx = np.append(idx, len(uv) - 1)
    return idx


def viterbi_offsets(score, smooth, max_jump):
    """Banded Viterbi. score (N,M); transition penalty smooth*dj^2 for
    |dj| <= max_jump (index units), forbidden otherwise. O(N*M*max_jump)."""
    n, m = score.shape
    J = int(max_jump)
    acc = score[0].astype(np.float64).copy()
    back = np.zeros((n, m), np.int16)
    for i in range(1, n):
        best = np.full(m, -np.inf)
        arg = np.zeros(m, np.int16)
        for d in range(-J, J + 1):          # cur j comes from prev j-d
            cand = np.full(m, -np.inf)
            if d >= 0:
                cand[d:] = acc[:m - d] if d else acc
            else:
                cand[:m + d] = acc[-d:]
            cand = cand - smooth * d * d
            upd = cand > best
            best = np.where(upd, cand, best)
            arg = np.where(upd, d, arg)
        back[i] = arg
        acc = best + score[i]
    path = np.empty(n, np.int64)
    path[-1] = int(np.argmax(acc))
    for i in range(n - 1, 0, -1):
        path[i - 1] = path[i] - back[i, path[i]]
    return path


def build_score(ridge: Ridge, conductors_uv, idx, nrm, tan, hw, offs,
                clip_z=6.0, align_pow=4):
    h, w = ridge.z.shape
    zc = np.minimum(ridge.z, clip_z)
    # expected doubled angle of the wire direction at each sample
    c2e = tan[:, 0] ** 2 - tan[:, 1] ** 2
    s2e = 2 * tan[:, 0] * tan[:, 1]
    score = np.zeros((len(idx), len(offs)), np.float32)
    inside_any = np.zeros_like(score, bool)
    per, per_in = [], []
    for c in conductors_uv:
        q = c[idx][:, None, :] + offs[None, :, None] * nrm[:, None, :]
        u, v = q[..., 0], q[..., 1]
        inside = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        coords = [v.ravel(), u.ravel()]
        zz = map_coordinates(zc, coords, order=1, mode="constant").reshape(u.shape)
        cc = map_coordinates(ridge.c2, coords, order=1, mode="constant").reshape(u.shape)
        ss = map_coordinates(ridge.s2, coords, order=1, mode="constant").reshape(u.shape)
        align = np.clip(cc * c2e[:, None] + ss * s2e[:, None], 0, 1) ** align_pow
        sc_c = np.where(inside, zz * align, 0.0).astype(np.float32)
        per.append(sc_c)
        per_in.append(inside)
        score += sc_c
        inside_any |= inside
    score /= len(conductors_uv)
    score[np.abs(offs)[None, :] > hw[:, None]] = -np.inf
    return score, inside_any, per, per_in


def _subpixel(score, path, offs):
    k = np.arange(len(path))
    sc = score[k, path]
    left = score[k, np.clip(path - 1, 0, len(offs) - 1)]
    right = score[k, np.clip(path + 1, 0, len(offs) - 1)]
    den = left - 2 * sc + right
    ok = np.isfinite(left) & np.isfinite(right) & (den < 0)
    res = offs[1] - offs[0]
    return offs[path] + np.where(ok, 0.5 * (left - right) / np.where(ok, den, 1), 0) * res


def refine_curve(ridge: Ridge, conductors_uv, halfwidth_px, step_px=3.0,
                 offset_res=0.5, smooth=0.3, max_slope=0.4, window=25, local_px=4.0,
                 min_sep_px=5.0):
    """Refine one continuous projected piece.

    Stage 1: joint comb search over all conductors inside the corridor.
    Stage 2: each conductor re-searched within +-local_px of the comb result
             (comb spacing itself is uncertain: parallax from camera/height error).
    Support = min over conductors (that are in view) of the windowed mean
    gated response along each conductor's own path.
    """
    ref = conductors_uv[0]
    n_all = len(ref)
    idx = resample_by_arclength(ref, step_px)
    nrm_all, tan_all = _normals(ref)
    nrm, tan = nrm_all[idx], tan_all[idx]
    hw = np.asarray(halfwidth_px, float)[idx]
    W = float(np.max(hw))
    offs = np.arange(-W, W + offset_res / 2, offset_res)
    score, inside_any, _, _ = build_score(ridge, conductors_uv, idx, nrm, tan, hw, offs)
    max_jump = max(1, int(np.ceil(max_slope * step_px / offset_res)))
    path = viterbi_offsets(score, smooth * offset_res ** 2, max_jump)
    o = np.clip(_subpixel(score, path, offs), -hw, hw)
    o_all = np.interp(np.arange(n_all), idx, o)
    comb = [c + o_all[:, None] * nrm_all for c in conductors_uv]
    # stage 2: local per-conductor search, window limited so teeth cannot merge
    nc = len(comb)
    if nc > 1:
        P = np.stack([c[idx] for c in comb])                      # (nc, n, 2)
        dmat = np.linalg.norm(P[:, None] - P[None, :], axis=-1)   # (nc, nc, n)
        dmat[np.arange(nc), np.arange(nc)] = np.inf
        nearest = dmat.min(axis=1)                                # (nc, n)
    else:
        nearest = np.full((1, len(idx)), np.inf)
    loffs = np.arange(-local_px, local_px + offset_res / 2, offset_res)
    win = min(window, len(idx))
    refined, sup_c, frac_in = [], [], []
    k = np.arange(len(idx))
    for ci, c in enumerate(comb):
        lhw = np.clip(0.3 * nearest[ci], offset_res, local_px)
        sc_c, ins_c, _, _ = build_score(ridge, [c], idx, nrm, tan, lhw, loffs)
        p_c = viterbi_offsets(sc_c, smooth * offset_res ** 2, max_jump)
        o_c = np.clip(_subpixel(sc_c, p_c, loffs), -local_px, local_px)
        refined.append(c + np.interp(np.arange(n_all), idx, o_c)[:, None] * nrm_all)
        inn = ins_c[k, p_c].astype(float)
        num = uniform_filter1d(np.where(inn > 0, sc_c[k, p_c], 0.0), size=win, mode="nearest")
        fin = uniform_filter1d(inn, size=win, mode="nearest")
        sup_c.append(num / np.maximum(fin, 1e-6))
        frac_in.append(fin)
    sup_c, frac_in = np.array(sup_c), np.array(frac_in)
    voting = frac_in >= 0.5                                   # out-of-view don't vote
    support = np.zeros(len(idx))
    for i in range(len(idx)):
        v = np.where(voting[:, i])[0]
        if len(v) == 0:
            continue
        if nc == 1:
            support[i] = sup_c[0, i]
            continue
        # merge conductors that overlap in the image (< min_sep_px) into one
        # voter (best member); a comb that collapses to a single image line
        # is indistinguishable from a road -> unconfirmed.
        P_i = np.stack([refined[c][idx[i]] for c in v])
        groups, used = [], np.zeros(len(v), bool)
        for a in range(len(v)):
            if used[a]:
                continue
            g = [a]; used[a] = True
            for b in range(a + 1, len(v)):
                if not used[b] and np.linalg.norm(P_i[a] - P_i[b]) < min_sep_px:
                    g.append(b); used[b] = True
            groups.append(g)
        n_visible_total = nc  # conductors expected on this span
        if len(groups) < 2 and n_visible_total > 1:
            continue
        support[i] = min(max(sup_c[v[j], i] for j in g) for g in groups)
    sup_all = np.interp(np.arange(n_all), idx, support)
    in_all = np.interp(np.arange(n_all), idx, inside_any[k, path].astype(float)) > 0.5
    return {"conductors": refined, "offset": o_all, "support": sup_all, "inside": in_all}
