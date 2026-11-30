"""End-to-end through the real-data path: OSM JSON + pose JSON + image -> CLI."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wirelabel.geo import LocalFrame                      # noqa: E402
from wirelabel.synth import render_scene                   # noqa: E402
from wirelabel.labels import rasterize                     # noqa: E402
from wirelabel.osm import to_powerlines, constant_ground   # noqa: E402

LAT0, LON0, N_GEOID = 45.27, 27.96, 37.5


def _scene_to_files(seed, tmp):
    sc = render_scene(seed)
    frame = LocalFrame(LAT0, LON0, 0.0)
    els, nid = [], 1
    for wi, ln in enumerate(sc["lines"]):
        ids = []
        for p in ln.supports_enu:
            # synth ENU z is height above flat ground at 0 m orthometric;
            # convert the ground point to lat/lon (frame has h0=0 ellipsoidal)
            lat, lon, _ = frame.from_enu(np.array([p[0], p[1], 0.0]))
            els.append({"type": "node", "id": nid, "lat": float(lat), "lon": float(lon),
                        "tags": {"power": "tower" if ln.kind == "tower" else "pole",
                                 "height": f"{p[2]:.3f}"}})
            ids.append(nid); nid += 1
        els.append({"type": "way", "id": 1000 + wi, "nodes": ids,
                    "tags": {"power": "line" if ln.kind == "tower" else "minor_line"}})
    osm = {"elements": els}
    cam = sc["cam"]
    lat, lon, _ = frame.from_enu(cam.t)
    K = sc["K"]
    pose = {"lat": float(lat), "lon": float(lon),
            "alt_ellipsoid_m": float(cam.t[2] + N_GEOID),
            "yaw_deg": cam.pose.yaw, "pitch_deg": cam.pose.pitch, "roll_deg": cam.pose.roll,
            "intrinsics": {"width": K.width, "height": K.height, "fx": K.fx, "fy": K.fy,
                           "cx": K.cx, "cy": K.cy}}
    (tmp / "osm.json").write_text(json.dumps(osm))
    (tmp / "pose.json").write_text(json.dumps(pose))
    cv2.imwrite(str(tmp / "frame.png"), sc["image"])
    return sc, osm, frame


def test_osm_conversion_reproduces_geometry(tmp_path):
    sc, osm, frame = _scene_to_files(113, tmp_path)
    # Frame anchored at camera lat/lon (as run_frame does) must give the same
    # geometry relative to the camera, after removing the geoid offset.
    lines = to_powerlines(osm, frame, constant_ground(0.0), N_GEOID)
    for a, b in zip(sc["lines"], lines):
        d = b.supports_enu - a.supports_enu
        np.testing.assert_allclose(d[:, :2], 0, atol=0.05)     # horizontal round trip
        np.testing.assert_allclose(d[:, 2], N_GEOID, atol=0.05)
        assert b.conductors == a.conductors


def test_cli_labels_match_truth(tmp_path):
    sc, _, _ = _scene_to_files(113, tmp_path)
    r = subprocess.run([sys.executable, str(ROOT / "run_frame.py"),
                        "--image", str(tmp_path / "frame.png"), "--pose", str(tmp_path / "pose.json"),
                        "--osm", str(tmp_path / "osm.json"), "--geoid", str(N_GEOID),
                        "--ground", "0", "--out", str(tmp_path / "out")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    mask = cv2.imread(str(tmp_path / "out" / "frame_mask.png"), 0) > 0
    rng_map = np.load(tmp_path / "out" / "frame_range.npy")
    h, w = mask.shape
    gm = np.zeros((h, w), np.uint8)
    gr = np.full((h, w), np.inf, np.float32)
    for uv, rr in sc["gt"]:
        rasterize(uv, rr, h, w, gm, gr, 1)
    d, (iy, ix) = distance_transform_edt(gm == 0, return_indices=True)
    assert mask.sum() > 1000
    assert (d[mask] <= 1.5).mean() > 0.95                     # precision
    assert (distance_transform_edt(~mask)[gm == 1] <= 1.5).mean() > 0.9   # recall (visible scene)
    rel = np.abs(rng_map[mask] - gr[iy[mask], ix[mask]]) / gr[iy[mask], ix[mask]]
    assert np.median(rel) < 0.01


def test_wrong_geoid_is_caught_by_refinement_not_silently_wrong(tmp_path):
    """Forgetting the geoid (N=0) shifts every wire ~37 m down. Either labels
    still land on real wires (refinement recovered) or nothing is labelled;
    never labels in the wrong place."""
    sc, _, _ = _scene_to_files(113, tmp_path)
    r = subprocess.run([sys.executable, str(ROOT / "run_frame.py"),
                        "--image", str(tmp_path / "frame.png"), "--pose", str(tmp_path / "pose.json"),
                        "--osm", str(tmp_path / "osm.json"), "--geoid", "0",
                        "--ground", "0", "--out", str(tmp_path / "out")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    mask = cv2.imread(str(tmp_path / "out" / "frame_mask.png"), 0) > 0
    if mask.sum():
        gm = np.zeros(mask.shape, np.uint8)
        for uv, rr in sc["gt"]:
            rasterize(uv, rr, *mask.shape, gm, None, 1)
        assert (distance_transform_edt(gm == 0)[mask] <= 3).mean() > 0.9
