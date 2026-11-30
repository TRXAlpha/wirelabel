"""Validate the labeller on synthetic scenes with exact ground truth.

python eval_synth.py --n 40
Reports label precision/recall (1.5 px tolerance), range error, by GT range bin,
and the same for the un-refined map projection (baseline).
"""
import argparse
import json
import numpy as np
from scipy.ndimage import distance_transform_edt

from wirelabel.synth import render_scene, perturb
from wirelabel.labels import label_frame, rasterize, Uncertainty
from wirelabel.refine import ridge_response

WBINS = [0, 0.1, 0.15, 0.25, 0.5, 1e9]   # wire width in px
TOL = 1.5


def gt_maps(gt, h, w):
    m = np.zeros((h, w), np.uint8)
    r = np.full((h, w), np.inf, np.float32)
    for uv, rr in gt:
        rasterize(uv, rr, h, w, m, r, 1)
    return m, r


def _wbin_key(i):
    hi = WBINS[i + 1]
    return f"{WBINS[i]}-{hi if hi < 1e8 else 'inf'}px"


def evaluate(n, seed0=0, unc=None, verbose=False):
    unc = unc or Uncertainty()
    agg = {k: [] for k in ["tp", "fp", "gt_hit", "gt_n", "prior_tp", "prior_fp",
                           "rel_err", "bin_hit", "bin_n", "ign_frac"]}
    for s in range(seed0, seed0 + n):
        sc = render_scene(s)
        rng = np.random.default_rng(10_000 + s)
        cam_n, lines_n = perturb(sc, rng)
        img = sc["image"]
        h, w = img.shape
        resp = ridge_response(img)
        out = label_frame(img, cam_n, lines_n, unc, resp=resp, return_debug=True)
        gm, gr = gt_maps(sc["gt"], h, w)
        # distance from every pixel to nearest GT wire pixel (+ its index)
        d_gt, (iy, ix) = distance_transform_edt(gm == 0, return_indices=True)
        lab = out["mask"] == 1
        tp = lab & (d_gt <= TOL)
        agg["tp"].append(tp.sum()); agg["fp"].append((lab & (d_gt > TOL)).sum())
        agg.setdefault("tp3", []).append((lab & (d_gt <= 3.0)).sum())
        agg.setdefault("far", []).append((lab & (d_gt > 10.0)).sum())
        agg.setdefault("nlab", []).append(lab.sum())
        # range error at true positives
        rl = out["range_m"][tp]; rt = gr[iy[tp], ix[tp]]
        if len(rl):
            agg["rel_err"].extend(list(np.abs(rl - rt) / rt))
        # recall
        d_lab = distance_transform_edt(~lab)
        g = gm == 1
        hit = g & (d_lab <= TOL)
        agg["gt_hit"].append(hit.sum()); agg["gt_n"].append(g.sum())
        width = sc["diameter_m"] * sc["K"].fx / gr[g]
        b = np.digitize(width, WBINS) - 1
        agg["bin_hit"].append(np.bincount(b, weights=hit[g], minlength=len(WBINS) - 1))
        agg["bin_n"].append(np.bincount(b, minlength=len(WBINS) - 1))
        agg.setdefault("align_ok", []).append(bool(out["align"] and out["align"].get("ok")))
        tp_ = sc["cam"].pose; cp = out["camera"].pose
        agg.setdefault("att_err_after", []).append(float(np.max(np.abs(
            [cp.yaw - tp_.yaw, cp.pitch - tp_.pitch, cp.roll - tp_.roll]))))
        agg.setdefault("att_err_before", []).append(float(np.max(np.abs(
            [cam_n.pose.yaw - tp_.yaw, cam_n.pose.pitch - tp_.pitch, cam_n.pose.roll - tp_.roll]))))
        agg["ign_frac"].append(out["ignore"].mean())
        # baseline: raw projection with perturbed map/pose
        pm = np.zeros((h, w), np.uint8)
        for d in out["debug"]:
            for uv, in zip(d["prior"]):
                rasterize(uv, d["range"], h, w, pm, None, 1)
        pl = pm == 1
        agg["prior_tp"].append((pl & (d_gt <= TOL)).sum())
        agg["prior_fp"].append((pl & (d_gt > TOL)).sum())
        if verbose:
            P = tp.sum() / max(lab.sum(), 1)
            al = out["align"] or {}
            print(f"seed {s}: f={sc['K'].fx:.0f} labelled={lab.sum()} prec={P:.3f} "
                  f"recall={hit.sum() / max(g.sum(), 1):.3f} align_ok={al.get('ok')} "
                  f"{al.get('reason', '')} att_err {agg['att_err_before'][-1]:.2f}->{agg['att_err_after'][-1]:.2f}", flush=True)
    S = lambda k: float(np.sum(agg[k]))
    bh, bn = np.sum(agg["bin_hit"], 0), np.sum(agg["bin_n"], 0)
    res = {
        "scenes": n,
        "precision@1.5px": S("tp") / max(S("tp") + S("fp"), 1),
        "precision@3px": S("tp3") / max(S("nlab"), 1),
        "labels_more_than_10px_off": S("far") / max(S("nlab"), 1),
        "recall@1.5px": S("gt_hit") / max(S("gt_n"), 1),
        "baseline_projection_precision@1.5px": S("prior_tp") / max(S("prior_tp") + S("prior_fp"), 1),
        "range_rel_err_median": float(np.median(agg["rel_err"])) if agg["rel_err"] else None,
        "range_rel_err_p95": float(np.percentile(agg["rel_err"], 95)) if agg["rel_err"] else None,
        "ignore_pixel_fraction": float(np.mean(agg["ign_frac"])),
        "recall_by_wire_width": {_wbin_key(i): (round(float(bh[i] / bn[i]), 3) if bn[i] else None)
                                 for i in range(len(WBINS) - 1)},
        "align_accepted_frac": float(np.mean(agg["align_ok"])),
        "att_max_err_deg_before_median": float(np.median(agg["att_err_before"])),
        "att_max_err_deg_after_median": float(np.median(agg["att_err_after"])),
        "att_err_after_when_accepted_max": float(max([e for e, o in zip(agg["att_err_after"], agg["align_ok"]) if o], default=float("nan"))),
    }
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.n, a.seed, verbose=a.v), indent=2))
