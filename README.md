# SatPass RF Lab

**Interactive 3D Satellite Pass Analyzer & Antenna RF Lab**

Interactive 3D visualization, SGP4 pass analyzer, and electromagnetic wave sandbox for VHF weather-satellite ground stations (METEOR M2-3/M2-4, NOAA 15/18/19).

It pairs two browser-based Three.js workspaces served locally from Python (no build step or CDN required):

- **Pass Analyzer (`/`)**: 3D site geometry (terrain, buildings, LiDAR trees, horizon mask, sky dome), multi-pass orbital arcs colored by FSPL-normalized relative gain, live raycasted LOS & 0.6× First Fresnel Zone hit markers, synchronized 2D charts (Gain vs Elevation, SNR & Residual, 96-bin RF Waterfall + Spectrum, Horizon, Polar), A/B pass comparison, 72-hour upcoming pass predictor, and an antenna tuning lab with automatic parameter fitting.
- **RF & Wave Sandbox (`/lab.html`)**: Local plane-wave lab for visualizing RHCP/LHCP/linear incoming waves, specular ground bounce and handedness flip, standing-wave current/charge animation on antenna elements, 3D radiation lobes (free space or over realistic soil/PEC), coax phasing stub calculator, and guided experiments comparing Crossed Turnstile, Horizontal/Vertical Dipoles, 120° V-Dipole, and QFH antennas.

## Screenshots

### 3D Pass Analyzer Overview
USGS 3DEP LiDAR neighborhood, 3D buildings & tree canopy, live ground-bounce radiation lobe, and color-mapped METEOR M2-3 orbital arc.

![3D Pass Analyzer Overview](photos/pass_analyzer_3d.png)

### Antenna Tuning Lab & Gain vs Elevation
Real-time Auto-Fit, link budget, 3D tree/building LOS hit marker, and measured vs modeled ground-bounce lobes/nulls.

![Antenna Tuning Lab and Gain vs Elevation](photos/tuning_lab_gain_el.png)

### RF & Wave Sandbox (`/lab.html`)
Interactive 3D helical RHCP wave propagation, 120° V-Dipole radiation pattern, live receiver mismatch meter, and elevation cut scope.

![RF and Wave Sandbox](photos/rf_wave_sandbox.png)

## Quick Start

Requires Python 3.10+ (and Node.js 18+ only if running the JS unit tests).

```bash
git clone https://github.com/JamesFisher24/satpass-rf-lab.git
cd satpass-rf-lab
pip install -r requirements.txt
python3 turnstile_studio.py
```

The server opens `http://127.0.0.1:8765` with the bundled **demo station** (`viewer_data/site_3d.json`, built from anonymized public-domain USGS 3DEP LiDAR + FEMA USA Structures geometry) and a **physically simulated METEOR M2-3 LRPT pass** (`passes/demo_meteor_m2-3.json`) so you can explore both workspaces immediately with no external data.

## Configuring Your Own Station

Keep personal coordinates, building data, and recordings out of Git by storing them in `local/` (already listed in `.gitignore`) and copying `site_config.example.json` to `site_config.json`.

### Option A: Flat Ground Site (No LiDAR Required)

Works anywhere in the world in seconds:

```bash
python3 build_viewer_data.py --flat-site \
  --site-name "My Station" \
  --lat 37.7749 --lon -122.4194 \
  --ground-elev-ft 50 --ant-agl 12 \
  --out-site local/site_3d.json
```

### Option B: 3D Site from USGS 3DEP LiDAR + FEMA USA Structures

Install the optional LiDAR dependency:

```bash
pip install "laspy[lazrs]>=2.5"
```

Download the USGS 3DEP EPT `.laz` tiles and FEMA building footprints for any US coordinate (uses only Python stdlib):

```bash
python3 fetch_site_data.py \
  --lat 40.08 --lon -82.93 \
  --radius-ft 450 \
  --out-dir local/site_raw
```

Then build your 3D site JSON (automatically separates buildings vs trees via FEMA footprints if the USGS dataset only provides Ground + Unclassified points):

```bash
python3 build_viewer_data.py --site-only \
  --ept-dir local/site_raw/ept_nodes \
  --fema-json local/site_raw/fema_structures.json \
  --lat 40.08 --lon -82.93 \
  --site-name "My Station" \
  --out-site local/site_3d.json \
  --anonymize
```

`--anonymize` replaces street addresses with generic labels (`Building #1`, `Building #2`, …). You can also add `--round-coords 2` if sharing a site bundle publicly.

### Running with Your Local Data

```bash
python3 turnstile_studio.py --local
```

This serves `local/site_3d.json`, `local/passes/`, and scans both `local/` and the repo root for `.ziq` recordings.

You can also specify explicit paths:

```bash
python3 turnstile_studio.py --site path/to/site_3d.json --passes-dir path/to/passes --ziq-dir path/to/iq
```

## Analyzing SatDump `.ziq` Recordings

SatDump ZIQ v1 (`zstd`-compressed `int8` I/Q) files named with a UTC timestamp (`YYYY-MM-DD_HH-MM-SS_*.ziq`) can be processed two ways:

1. **From the Web UI**: Click **+ Pass**, choose a `.ziq` file from the dropdown, fetch or paste a TLE, and click **Run Doppler Lock & Load**. The server fits the UTC time offset and LO drift via `iq²`/`iq⁴` carrier Doppler recovery, bakes a 96-bin waterfall, and saves the pass JSON.
2. **From the CLI** (exports CSV + 4-panel PNG summary):

```bash
python3 analyze_turnstile_pass.py \
  --ziq local/2026-12-21_01-40-22_1024000SPS_137900000Hz.ziq \
  --config site_config.json \
  --out-csv local/outputs/pass_correlation.csv \
  --out-png local/outputs/turnstile_analysis.png
```

For a standalone LiDAR obstruction plot and 360° horizon CSV:

```bash
python3 analyze_site_obstructions.py \
  --config site_config.json \
  --pass-csv local/outputs/pass_correlation.csv \
  --out-csv local/outputs/site_horizon_profile.csv \
  --out-png local/outputs/site_obstruction_analysis.png
```

## Regenerating Demo / Simulated Pass Data

Generate a realistic simulated METEOR M2-3 pass (ITU-R P.526 knife-edge building diffraction, soft VHF tree attenuation, correlated multipath fading, and raised-cosine OQPSK waterfall) for any `site_3d.json`:

```bash
python3 build_viewer_data.py --sim-pass \
  --site-json viewer_data/site_3d.json \
  --out-pass passes/demo_meteor_m2-3.json
```

Or rebuild a fully synthetic offline site + simulated pass without downloading LiDAR:

```bash
python3 build_viewer_data.py --demo
```

## Running Tests

```bash
node --test tests/rf_model.test.mjs
python3 -m unittest discover -s tests -v
```

## Project Structure

```text
turnstile_studio.py         # Local HTTP server & REST API (/api/*)
fetch_site_data.py          # Stdlib fetcher for USGS 3DEP LiDAR & FEMA building footprints
analyze_turnstile_pass.py   # Self-contained SGP4 propagator & .ziq Doppler analyzer
analyze_site_obstructions.py# Optional USGS LiDAR + FEMA building horizon analysis
build_viewer_data.py        # Site/pass JSON builder (--demo, --sim-pass, --flat-site, --site-only, --pass-only)
site_config.example.json    # Example station configuration
viewer/
  index.html, app.js        # 3D Pass Analyzer workspace
  lab.html, lab.js          # RF & Wave Sandbox workspace
  charts.js                 # Synchronized 2D Canvas chart deck & waterfall
  rf_model.js               # Pure EM physics, auto-fit solver, A/B compare, colormaps
  styles.css                # Shared dark-mode UI styling
  vendor/                   # Bundled Three.js r170 & OrbitControls (MIT)
viewer_data/site_3d.json    # Bundled anonymized USGS 3DEP + FEMA demo site
passes/demo_meteor_m2-3.json# Bundled simulated METEOR M2-3 LRPT pass
photos/                     # README screenshots
tests/                      # Node.js physics tests & Python backend/API tests
```

## Third-Party Attributions

- **Three.js r170** (`viewer/vendor/three.module.min.js` and `viewer/vendor/OrbitControls.js`) — © 2010–2024 three.js authors, licensed under the MIT License. See [`viewer/vendor/LICENSE.threejs`](viewer/vendor/LICENSE.threejs).

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).
