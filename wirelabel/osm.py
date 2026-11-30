"""OpenStreetMap power lines -> PowerLine objects in a local ENU frame.

Fetch (on a machine with internet):
    python -m wirelabel.osm fetch --bbox 45.20,27.85,45.35,28.05 -o lines.json

Height model
- Ground elevation h_ground comes from a DEM (orthometric, e.g. Copernicus
  GLO-30, EGM2008) or a constant. GNSS altitude is ellipsoidal (WGS84).
  ellipsoidal = orthometric + geoid_undulation. Get N for your area from
  an EGM2008 calculator (about +30..+40 m in Romania; this is not a constant,
  so look it up for your site). If you skip this, every wire is off by N
  metres vertically.
- Attachment height above ground: node `height` tag if present, else a default
  per node type (tower/pole) and line type (line/minor_line).
"""
import json
import sys
import argparse
import urllib.request
import urllib.parse
import numpy as np

from .geo import LocalFrame
from .labels_geom import PowerLine

OVERPASS = "https://overpass-api.de/api/interpreter"

# Attachment height of the (highest) conductor above ground, metres.
DEFAULT_HEIGHT = {"tower": 25.0, "pole": 10.0, "portal": 15.0, "insulator": 10.0}
DEFAULT_LINE_HEIGHT = {"line": 25.0, "minor_line": 9.0, "cable": 9.0}
# Conductor layout (lateral m, vertical m) relative to the attachment point.
DEFAULT_LAYOUT = {
    "line": [(-4.0, 0.0), (0.0, 3.0), (4.0, 0.0)],      # generic single-circuit tower
    "minor_line": [(-0.6, 0.0), (0.6, 0.0)],             # LV/MV pole, 2 visible conductors
    "cable": [(0.0, 0.0)],                               # aerial bundled cable
}
DEFAULT_SAG = {"line": 0.035, "minor_line": 0.02, "cable": 0.02}


def overpass_query(bbox):
    s, w, n, e = bbox
    return f"""[out:json][timeout:120];
(
  way["power"~"^(line|minor_line)$"]({s},{w},{n},{e});
  way["power"="cable"]["location"="overhead"]({s},{w},{n},{e});
);
(._;>;);
out body;"""


def fetch(bbox, url=OVERPASS):
    data = urllib.parse.urlencode({"data": overpass_query(bbox)}).encode()
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "wirelabel/0.1"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def _num(v):
    try:
        return float(str(v).split(";")[0].replace("m", "").strip())
    except (TypeError, ValueError):
        return None


def to_powerlines(osm_json, frame: LocalFrame, ground_fn, geoid_undulation_m,
                  layout=None, sag=None):
    """ground_fn(lat, lon) -> orthometric ground elevation [m] (arrays ok).
    Returns list[PowerLine] with supports in ENU of `frame` (ellipsoidal)."""
    layout = {**DEFAULT_LAYOUT, **(layout or {})}
    sag = {**DEFAULT_SAG, **(sag or {})}
    nodes = {el["id"]: el for el in osm_json["elements"] if el["type"] == "node"}
    lines = []
    for el in osm_json["elements"]:
        if el["type"] != "way":
            continue
        tags = el.get("tags", {})
        kind = tags.get("power", "line")
        if kind not in layout:
            continue
        nd = [nodes[i] for i in el["nodes"] if i in nodes]
        if len(nd) < 2:
            continue
        lat = np.array([n["lat"] for n in nd])
        lon = np.array([n["lon"] for n in nd])
        hagl = []
        for n in nd:
            t = n.get("tags", {})
            h = _num(t.get("height"))
            if h is None:
                h = DEFAULT_HEIGHT.get(t.get("power"), DEFAULT_LINE_HEIGHT[kind])
            hagl.append(h)
        ground = np.asarray(ground_fn(lat, lon), float)
        h_ell = ground + np.array(hagl) + geoid_undulation_m
        enu = frame.to_enu(lat, lon, h_ell)
        lines.append(PowerLine(enu, sag[kind], layout[kind], kind, f"way/{el['id']}"))
    return lines


def constant_ground(elev_m):
    return lambda lat, lon: np.full(np.shape(lat), float(elev_m))


def geotiff_ground(path):
    """DEM sampler (bilinear). Needs `rasterio` (pip install rasterio)."""
    import rasterio
    from rasterio.warp import transform as _tx
    ds = rasterio.open(path)
    band = ds.read(1).astype(float)

    def fn(lat, lon):
        lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
        if ds.crs and ds.crs.to_epsg() != 4326:
            xs, ys = _tx("EPSG:4326", ds.crs, list(lon), list(lat))
        else:
            xs, ys = lon, lat
        inv = ~ds.transform
        cols, rows = inv * (np.asarray(xs), np.asarray(ys))
        cols, rows = np.asarray(cols) - 0.5, np.asarray(rows) - 0.5
        c0, r0 = np.floor(cols).astype(int), np.floor(rows).astype(int)
        fc, fr = cols - c0, rows - r0
        c0 = np.clip(c0, 0, band.shape[1] - 2); r0 = np.clip(r0, 0, band.shape[0] - 2)
        v = (band[r0, c0] * (1 - fc) * (1 - fr) + band[r0, c0 + 1] * fc * (1 - fr)
             + band[r0 + 1, c0] * (1 - fc) * fr + band[r0 + 1, c0 + 1] * fc * fr)
        return v
    return fn


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--bbox", required=True, help="south,west,north,east")
    f.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    bbox = [float(x) for x in a.bbox.split(",")]
    js = fetch(bbox)
    with open(a.out, "w") as fh:
        json.dump(js, fh)
    ways = sum(1 for e in js["elements"] if e["type"] == "way")
    print(f"saved {ways} power ways to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
