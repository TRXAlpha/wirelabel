# wirelabel

![overlay](docs/example_overlay.png)
*Blue: raw map projection (~50 px off). Red: accepted labels. Orange: ignore. Roads are not labelled.*

> **Status:** validated on synthetic scenes only. No real flight frames yet.

Auto-labels power-line wires in forward-looking aerial images. It uses OpenStreetMap
power lines plus the aircraft pose. Each labelled pixel gets a **metric range**. The
goal is a long-range, range-annotated wire benchmark (detection-vs-distance curves),
without hand labelling.

## Pipeline

1. **Map → 3D wires.** It reads OSM `power=line|minor_line` ways. Pole-top heights
   come from the DEM, the `height` tag or a default, plus the geoid offset. Each span
   gets a true catenary, and conductors get a layout per line type.
2. **Project.** It projects into a pinhole camera (aerospace yaw/pitch/roll,
   camera mount, OpenCV distortion). It computes range per point and an
   **uncertainty corridor** per point from the map, height, sag, GNSS and attitude
   errors.
3. **Ridge filter.** A multi-scale Hessian line filter finds both dark and bright
   wires. It suppresses step edges and normalises to a z-score against measured
   sensor noise.
4. **Snap (2 stages).** A banded Viterbi path search in the corridor finds the
   offset for the whole conductor comb. It only counts ridges that run parallel
   to the predicted wire. Then each conductor gets a local search. That search
   can't let two conductors merge into one.
5. **Accept or ignore.** A sample becomes a wire label only if all these hold:
   - every visible conductor group has support,
   - the comb does not collapse into one image line,
   - the span's offset is a smooth cubic (map and pose errors can't make kinks).

   Everything else under the map prior becomes **ignore** (do not train on it),
   never "background".

Outputs per frame: `mask` (wire), `ignore`, `range_m` (float32, `inf` where there is no wire).

## Results (synthetic, 60 held-out scenes, never tuned on)

Errors injected: 3 m OSM pole position, 2 m height, ±0.8% sag, 3 m GNSS, 0.5° attitude.
Lenses: 40° and 15° HFOV at 1920×1080. Conductor diameter 2.5 cm. Distractors: roads
and field edges.

| metric | value |
|---|---|
| label precision @1.5 px | **96.0%** |
| label precision @3 px | **99.0%** |
| labels >10 px off | 0.6% |
| raw map projection precision (baseline) | 7.2% |
| recall, wire width >0.5 px | 93.6% |
| recall, 0.25–0.5 px | 82.9% |
| recall, 0.15–0.25 px | 50.6% |
| recall, <0.15 px | ~0–10% (wire is at noise level) |
| range error, median / p95 | 0.6% / 2.1% |

Reproduce with `python eval_synth.py --n 60 --seed 200`. Tests: `pytest tests` (18 tests,
including the CLI end to end through OSM JSON and the geoid conversion).

**Physics finding:** wire width in pixels is `d·f/range`. Wires under about 0.15 px are
invisible in one frame. So detection range is set by the optics. For a 2.5 cm
conductor, the limit is about 450 m with a 40° lens and about 1.2 km with a 15° lens
at 1080p.

## Install

```bash
pip install -r requirements.txt
pytest tests
```

## Real data

```bash
# 1) on a machine with internet
python -m wirelabel.osm fetch --bbox S,W,N,E -o lines.json
# 2) per frame (pose.json format: see run_frame.py docstring)
python run_frame.py --image f.jpg --pose pose.json --osm lines.json \
       --geoid <N_metres> --dem copernicus.tif --out out/
```

- **Geoid:** GNSS altitude is ellipsoidal, while DEMs are orthometric. Pass the
  EGM2008 undulation N for your site (about +30 to +40 m in Romania; look it up).
- **Camera:** you need intrinsics from a checkerboard calibration and the time sync
  between video and telemetry. A 100 ms sync error at 30 m/s is 3 m, and a yaw
  rate of 10°/s gives 1°.
- `--align` turns on a global attitude fit. It is accepted only when fits on even
  and odd spans agree. On the synthetic set it was never accepted: for one
  near-horizontal line, yaw can't be observed. That gate is working correctly,
  so the option is off by default.

## Known limitations (in order of importance)

1. **Synthetic validation only.** The renderer covers sub-pixel coverage, blur,
   noise and line distractors. It does not cover haze, compression, rolling
   shutter, terrain occlusion, trees or real textures. Expect real numbers to be
   worse until you check them on a few hand-labelled real frames.
2. **Collapsed combs are ignored.** When the conductors of a 2-wire line project
   less than 5 px apart, one frame can't tell them from a road. They become
   `ignore`. This was the main recall loss. Fix: video. Wires 9–25 m above the
   ground have different parallax from roads.
3. **Single-conductor lines** (`power=cable`) get no comb protection. They pass on
   support and shape tests only.
4. **Conductor layouts and heights are defaults**, not surveyed values. Wrong
   layouts lower recall (support fails). They don't lower precision.
5. **OSM coverage:** distribution lines are often missing from OSM. Check your
   area first.
6. Runtime is about 1–2 s per 1080p frame (CPU, numpy).

## Prior art and what is new here

The core idea, generating training labels by projecting map data with the vehicle
pose and then refining with image appearance, is **not new**:
- Laddha et al., *Map-Supervised Road Detection*, IV 2016 (roads, from OpenStreetMap).
- Missaoui et al., *Map-aided annotation for pole base detection* (poles, from HD maps).

Related wire work: Gwizdała et al. (EPFL, 2024/2025) for distant cable and pylon
detection from aircraft; Madaan et al. (CMU, 2017) for wire segmentation from
synthetic data; UCorr (2025) for joint wire segmentation and depth.

What this repo adds, as far as we found:
- the map-projection approach applied to **overhead wires** from a forward aircraft camera,
- **per-pixel metric range** labels,
- wire-specific gates: multi-conductor comb minimum, catenary span-shape check,
  comb-collapse rejection, and an ignore class instead of a background class.

## Files

- `wirelabel/geo.py`: WGS84 ↔ ECEF ↔ ENU conversions
- `wirelabel/catenary.py`: span geometry
- `wirelabel/camera.py`: projection
- `wirelabel/refine.py`: ridge filter, Viterbi, two-stage snap, support
- `wirelabel/labels.py`: frame labeller
- `wirelabel/align.py`: gated global attitude fit
- `wirelabel/osm.py`: Overpass fetch, heights, DEM
- `wirelabel/synth.py`: synthetic scenes
- `eval_synth.py`, `calibrate.py`, `run_frame.py`
