# SatPass RF Lab

**Interactive 3D Satellite Pass Analyzer & Site Obstruction Studio**

A lightweight, local Three.js web app (no build step or CDN required) for analyzing VHF weather-satellite passes (METEOR M2-3/M2-4, NOAA 15/18/19) against real 3D neighborhood geometry across **multiple ground station locations**.

- **Multi-Location Site Switcher (`sites/`)**: Add and switch between any number of stations right from the header — choose **OpenStreetMap 3D** (worldwide, no extra packages), **Flat Ground** (instant, offline), or **USGS 3DEP LiDAR + FEMA** (US high-resolution point clouds).
- **3D Obstruction & Fresnel Analysis**: Extruded buildings, tree canopy point clouds, 360° horizon curtain, live raycasted line-of-sight & 0.6× First Fresnel Zone hit markers, and color-mapped orbital pass arcs.
- **5 Antenna Models & Auto-Fit Tuning Lab**: Compare **Crossed Turnstile** (with optional λ/4 reflector), **120° V-Dipole**, **QFH**, **Horizontal Dipole**, and **Vertical Dipole** radiation lobes and ground-bounce nulls directly against measured pass data — and **Save to Site** to persist each station's default antenna setup.
- **Multi-Format IQ Support & 3 Signal Modes**: Analyze SatDump `.ziq` (`int8`/`int16`/`float32`, zstd or raw) and 2-channel `.wav` I/Q recordings (PCM or IEEE float from SDR++, SDR#, GQRX, Airspy) with **METEOR LRPT**, **NOAA APT**, and **Generic / Filename UTC** modes.
- **Synchronized 2D Charts, Horizon Export, `ft / m` Toggle & 72h Predictor**: Gain vs Elevation, SNR & Residual, 96-bin RF Waterfall + Spectrum, Horizon, Polar skyplot, A/B matched-elevation pass comparison, 1-click **360° horizon mask export** (CSV / Gpredict & SatDump `.txt`), Imperial/Metric (`ft / m`) unit toggle, and 72-hour upcoming pass previews in 3D.

## Screenshots

### 3D Pass Analyzer Overview
Anonymized USGS 3DEP LiDAR neighborhood, 3D buildings & tree canopy, live ground-bounce radiation lobe, and color-mapped METEOR M2-3 orbital arc.

![3D Pass Analyzer Overview](photos/pass_analyzer_3d.png)

### Antenna Tuning Lab & Gain vs Elevation
Real-time Auto-Fit, link budget, 3D tree/building LOS hit marker, and measured vs modeled ground-bounce lobes/nulls.

![Antenna Tuning Lab and Gain vs Elevation](photos/tuning_lab_gain_el.png)

## Quick Start

Requires Python 3.10+ (and Node.js 18+ only if running the JS unit tests).

```bash
git clone https://github.com/JamesFisher24/satpass-rf-lab.git
cd satpass-rf-lab
pip install -r requirements.txt
python3 satpass_lab.py
```

The server opens `http://127.0.0.1:8765` with the bundled **demo station** (`sites/demo_suburban/`, built from anonymized public-domain USGS 3DEP LiDAR + FEMA USA Structures geometry) and a **physically simulated METEOR M2-3 LRPT pass** so you can explore immediately with no external data.

## Adding Your Own Locations

### Option 1: From the Web UI (Fastest)
Click **+ Site** in the header, enter a name and coordinates (or click **Locate**), pick a geometry source, and hit **Create Site**:
- **OpenStreetMap 3D (Worldwide)**: Fetches real building footprints and mapped trees via Overpass API using only the Python standard library.
- **Flat Ground (Offline)**: Creates an instant clear-horizon station anywhere on Earth.
- **USGS 3DEP LiDAR + FEMA (US)**: Downloads high-resolution point clouds and building footprints (requires optional `pip install "laspy[lazrs]>=2.5"`).

User-created sites are stored in `sites/<site_id>/` and are automatically **gitignored** (only `sites/demo_suburban/` is tracked in Git).

### Option 2: From the CLI

**OpenStreetMap 3D (Worldwide, no extra packages):**
```bash
python3 fetch_site_data.py --osm \
  --lat 51.5074 --lon -0.1278 \
  --site-name "London Station" \
  --out-site sites/london/site_3d.json \
  --anonymize
```

**Flat Ground (Offline):**
```bash
python3 build_viewer_data.py --flat-site \
  --site-name "Portable Field Site" \
  --lat 37.7749 --lon -122.4194 \
  --ground-elev-ft 50 --ant-agl 12 \
  --out-site sites/field/site_3d.json
```

**USGS 3DEP LiDAR + FEMA (US):**
```bash
pip install "laspy[lazrs]>=2.5"
python3 fetch_site_data.py --lat 40.08 --lon -82.93 --radius-ft 450 --out-dir local/site_raw
python3 build_viewer_data.py --site-only \
  --ept-dir local/site_raw/ept_nodes \
  --fema-json local/site_raw/fema_structures.json \
  --lat 40.08 --lon -82.93 \
  --site-name "My Station" \
  --out-site local/site_3d.json \
  --anonymize
```

To default to a legacy `local/` folder at startup (while still keeping the Site Switcher available):
```bash
python3 satpass_lab.py --local
```

## Analyzing IQ Recordings (`.ziq` & `.wav`)

SatPass RF Lab reads recordings directly in place (no copying of multi-GB files):

- **Formats**: SatDump `.ziq` v1 (`int8`, `int16`, or `float32`; `zstd`-compressed or uncompressed) and standard 2-channel `.wav` I/Q (PCM 8/16/32-bit or IEEE `float32` from SDR++, SDR#, GQRX, and Airspy).
- **Signal Modes**:
  - **METEOR LRPT (72k QPSK)**: `iq²` / `iq⁴` carrier recovery and Doppler lock (±30 kHz).
  - **NOAA APT (FM Carrier)**: FM carrier peak Doppler lock (±18 kHz).
  - **Generic / Filename UTC (No Lock)**: Uses the recording timestamp without requiring a carrier lock (±25 kHz). Falls back gracefully if fewer than 5 carrier points are detected.
- **Timestamp Formats**: Automatically parses UTC timestamps from SatDump (`YYYY-MM-DD_HH-MM-SS`), SDR++ (`HH-MM-SS_DD-MM-YYYY`), and SDR#/GQRX (`YYYYMMDD_HHMMSS[Z]`), plus an optional **Start UTC Override** in the modal.

1. **From the Web UI**: Select your active site, click **+ Pass**, optionally save your external **Recordings Folder** (persisted in gitignored `studio_settings.json`), choose a `.ziq` or `.wav` recording, select the signal mode, fetch or paste a TLE, and run analysis.
2. **Exporting a Horizon Mask**: Open **Layers ▾** in the header and choose **Export Horizon CSV** or **Export Horizon Mask (.txt)** (`az el` format for Gpredict, SatDump, and Look4Sat).
3. **Per-Site Antenna Defaults**: Tune your antenna in the **Tuning Lab** and click **Save to Site** to persist that setup in the site's `site_3d.json`.
4. **From the CLI** (exports CSV + 4-panel PNG summary):

```bash
python3 analyze_pass.py \
  --ziq local/2026-12-21_01-40-22_1024000SPS_137900000Hz.ziq \
  --config site_config.json \
  --out-csv local/outputs/pass_correlation.csv \
  --out-png local/outputs/pass_analysis.png
```

## Generating Simulated Pass Data

Generate a realistic simulated METEOR M2-3 pass (ITU-R P.526 knife-edge building diffraction, soft VHF tree attenuation, correlated multipath fading, and raised-cosine OQPSK waterfall) for any `site_3d.json`:

```bash
python3 build_viewer_data.py --sim-pass \
  --site-json sites/demo_suburban/site_3d.json \
  --out-pass sites/demo_suburban/passes/demo_meteor_m2-3.json
```

## Running Tests

```bash
node --test tests/rf_model.test.mjs
python3 -m unittest discover -s tests -v
```

## Project Structure

```text
satpass_lab.py               # Local HTTP server & multi-site REST API (/api/*)
fetch_site_data.py          # Stdlib fetcher for OpenStreetMap 3D (worldwide) & USGS/FEMA (US)
analyze_pass.py             # Self-contained SGP4 propagator & .ziq Doppler analyzer
analyze_site_obstructions.py# Optional USGS LiDAR + FEMA building horizon analysis
build_viewer_data.py        # Site/pass JSON builder (--demo, --sim-pass, --flat-site, --site-only, --pass-only)
site_config.example.json    # Example station configuration
viewer/
  index.html, app.js        # 3D Pass Analyzer workspace
  charts.js                 # Synchronized 2D Canvas chart deck & waterfall
  rf_model.js               # Pure EM physics (5 antenna types), auto-fit solver, A/B compare
  styles.css                # Dark-mode UI styling
  vendor/                   # Bundled Three.js r170 & OrbitControls (MIT)
sites/
  demo_suburban/            # Bundled anonymized USGS 3DEP + FEMA demo site & simulated pass
photos/                     # README screenshots
tests/                      # Node.js physics tests & Python backend/API tests
```

## Third-Party Attributions

- **Three.js r170** (`viewer/vendor/three.module.min.js` and `viewer/vendor/OrbitControls.js`) — © 2010–2024 three.js authors, licensed under the MIT License. See [`viewer/vendor/LICENSE.threejs`](viewer/vendor/LICENSE.threejs).

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).
