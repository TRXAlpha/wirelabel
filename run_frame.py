"""Label one real frame.

python run_frame.py --image f.jpg --pose pose.json --osm lines.json \
    --geoid 37.5 --ground 20 --out out/

pose.json:
{
  "lat": 45.27, "lon": 27.96, "alt_ellipsoid_m": 250.0,
  "yaw_deg": 92.0, "pitch_deg": -4.0, "roll_deg": 1.5,
  "mount": {"yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0},
  "intrinsics": {"width": 1920, "height": 1080, "fx": 2638, "fy": 2638,
                 "cx": 959.5, "cy": 539.5, "dist": [0, 0, 0, 0, 0]},
  "sigma": {"cam_pos_m": 3, "att_deg": 0.5}
}
Outputs: <stem>_mask.png, <stem>_ignore.png, <stem>_range.npy, <stem>_overlay.jpg
"""
import argparse
import json
import os
import numpy as np
import cv2

from wirelabel.geo import LocalFrame
from wirelabel.camera import Camera, Intrinsics, Pose
from wirelabel.osm import to_powerlines, constant_ground, geotiff_ground
from wirelabel.labels import label_frame, Uncertainty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--pose", required=True)
    ap.add_argument("--osm", required=True)
    ap.add_argument("--geoid", type=float, required=True,
                    help="geoid undulation N [m] at the site (EGM2008)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ground", type=float, help="constant ground elevation (orthometric) [m]")
    g.add_argument("--dem", help="DEM GeoTIFF (orthometric heights); needs rasterio")
    ap.add_argument("--out", default="out")
    ap.add_argument("--align", action="store_true", help="try global attitude fit (gated)")
    a = ap.parse_args()

    P = json.load(open(a.pose))
    frame = LocalFrame(P["lat"], P["lon"], 0.0)
    I = P["intrinsics"]
    K = Intrinsics(I["width"], I["height"], I["fx"], I["fy"], I["cx"], I["cy"],
                   np.array(I.get("dist", [0, 0, 0, 0, 0]), float))
    m = P.get("mount", {})
    pose = Pose(frame.to_enu(P["lat"], P["lon"], P["alt_ellipsoid_m"]),
                P["yaw_deg"], P["pitch_deg"], P["roll_deg"],
                m.get("yaw_deg", 0), m.get("pitch_deg", 0), m.get("roll_deg", 0))
    cam = Camera(K, pose)
    ground = constant_ground(a.ground) if a.ground is not None else geotiff_ground(a.dem)
    lines = to_powerlines(json.load(open(a.osm)), frame, ground, a.geoid)
    sig = P.get("sigma", {})
    unc = Uncertainty(cam_pos_m=sig.get("cam_pos_m", 3.0), att_deg=sig.get("att_deg", 0.5))

    img = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    if img.shape != (K.height, K.width):
        raise SystemExit(f"image is {img.shape[::-1]}, intrinsics say {(K.width, K.height)}")
    out = label_frame(img, cam, lines, unc, align=a.align, return_debug=True)

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, os.path.splitext(os.path.basename(a.image))[0])
    cv2.imwrite(stem + "_mask.png", out["mask"] * 255)
    cv2.imwrite(stem + "_ignore.png", out["ignore"] * 255)
    np.save(stem + "_range.npy", out["range_m"])
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for d in out["debug"]:
        for p in d["prior"]:
            cv2.polylines(vis, [np.round(p).astype(np.int32)], False, (255, 0, 0), 1)
    vis[out["ignore"] == 1] = (0, 200, 255)
    vis[out["mask"] == 1] = (0, 0, 255)
    cv2.imwrite(stem + "_overlay.jpg", vis)
    n = int(out["mask"].sum())
    print(json.dumps({"lines_in_map": len(lines), "wire_pixels": n,
                      "ignore_pixels": int(out["ignore"].sum()),
                      "align": {k: v for k, v in (out["align"] or {}).items() if k != "surface"}}))


if __name__ == "__main__":
    main()
