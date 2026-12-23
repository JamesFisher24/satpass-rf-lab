# SatPass RF Lab

A local 3D tool for analyzing VHF weather-satellite passes (METEOR M2-3/M2-4, NOAA 15/18/19) against real buildings, trees, and antenna ground-bounce patterns. Runs in your browser via a local Python server with no build step or cloud services.

![SatPass RF Lab](photos/satpass_rf_lab.png)

## What it does

- **3D site obstructions**: Loads real buildings and trees around your antenna from **OpenStreetMap** (worldwide), **USGS 3DEP LiDAR + FEMA** (US), or **Flat Ground** (offline), and flags line-of-sight and 0.6× Fresnel zone hits.
- **IQ pass analysis**: Reads SatDump `.ziq` (`int8`/`int16`/`float32`, zstd or raw) and 2-channel `.wav` I/Q recordings (SDR++, SDR#, GQRX, Airspy), locks timestamps via Doppler shift (METEOR LRPT, NOAA APT, or filename UTC), and plots SNR, FSPL-normalized gain, and a 96-bin waterfall.
- **Antenna modeling & Auto-Fit**: Models **Crossed Turnstile** (with optional λ/4 reflector), **120° V-Dipole**, **QFH**, **Horizontal Dipole**, and **Vertical Dipole** radiation lobes and ground-bounce nulls, fits model parameters to your pass data, and saves per-site antenna defaults.
- **Pass comparison & predictor**: Compares two passes at matched elevations (A/B delta) and previews upcoming 72-hour passes in 3D.
- **Horizon mask export**: Exports your 360° obstruction profile as CSV or `az el` `.txt` masks for Gpredict, SatDump, and Look4Sat.

## How to use it

### 1. Install and run

Requires Python 3.10+.

```bash
git clone https://github.com/JamesFisher24/satpass-rf-lab.git
cd satpass-rf-lab
pip install -r requirements.txt
python3 satpass_lab.py
```

This opens `http://127.0.0.1:8765` with a bundled demo site and simulated METEOR M2-3 pass so you can try everything immediately.

### 2. Add your location

Click **+ Site** in the header, enter your coordinates (or click **Locate**), set your antenna height, and pick a geometry source:
- **OpenStreetMap 3D** — fast, works worldwide.
- **USGS 3DEP LiDAR + FEMA** — higher detail in the US (includes tree canopy height).
- **Flat Ground** — instant clear horizon, works offline.

Custom sites are saved under `sites/` (gitignored). Switch stations anytime using the header dropdown.

### 3. Analyze a recording

1. Click **+ Pass** in the header.
2. Optionally set your **Recordings Folder** and click **Save Folder** (scanned in place without copying files; saved in gitignored `studio_settings.json`).
3. Pick a `.ziq` or `.wav` recording, select the signal mode (**METEOR LRPT**, **NOAA APT**, or **Generic / Filename UTC**), fetch or paste a TLE, and click **Run Doppler Lock & Load**.

Timestamps are parsed automatically from SatDump (`YYYY-MM-DD_HH-MM-SS`), SDR++ (`HH-MM-SS_DD-MM-YYYY`), and SDR#/GQRX (`YYYYMMDD_HHMMSSZ`) filenames, or you can enter a manual **Start UTC Override**.

### 4. Tune, compare, and export

- **Scrub / play**: Drag the timeline or click any chart (Gain vs El, SNR & Residual, Waterfall/Spectrum, Horizon, Polar) to move the satellite in 3D.
- **Tuning Lab**: Switch antenna types, adjust height (`ft / m` toggle in the header), run **Auto-Fit** against your pass, and click **Save to Site** to keep your setup.
- **Predict passes**: Use the **Upcoming Pass Predictor** to preview future passes in 3D with your current antenna settings.
- **Export horizon mask**: Open **Layers ▾** → **Export Horizon CSV** or **Export Horizon Mask (.txt)**.

## Tests

```bash
node --test tests/rf_model.test.mjs
python3 -m unittest discover -s tests -v
```

## License

MIT — see [`LICENSE`](LICENSE). Bundles Three.js r170 (`viewer/vendor/`, MIT — see [`viewer/vendor/LICENSE.threejs`](viewer/vendor/LICENSE.threejs)).
