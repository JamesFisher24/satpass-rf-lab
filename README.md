# SatPass RF Lab

A local 3D tool for analyzing VHF weather-satellite passes (METEOR, NOAA) against real buildings, trees, and antenna radiation patterns. Runs locally in your browser with Python.

![SatPass RF Lab](photos/satpass_rf_lab.png)

## Features

- **3D Site Obstructions**: Loads nearby buildings and trees from OpenStreetMap (worldwide), USGS 3DEP LiDAR + FEMA (US), or a flat offline horizon, and highlights line-of-sight and Fresnel zone blockages.
- **IQ Pass Analysis**: Reads SatDump `.ziq` and 2-channel `.wav` recordings (SDR++, SDR#, GQRX, Airspy), aligns timing via Doppler shift, and plots SNR, signal gain, and waterfall spectra.
- **Antenna Modeling & Auto-Fit**: Models Crossed Turnstile (with optional reflector), 120° V-Dipole, QFH, Horizontal Dipole, and Vertical Dipole patterns with ground-bounce nulls, and fits antenna parameters to measured pass data.
- **Pass Comparison & Predictor**: Compares two passes at matched elevations and previews upcoming 72-hour passes in 3D.
- **Horizon Mask Export**: Exports your 360° obstruction profile for Gpredict, SatDump, and Look4Sat (`.txt` or `.csv`).

## Quick Start

Requires Python 3.10+.

```bash
git clone https://github.com/JamesFisher24/satpass-rf-lab.git
cd satpass-rf-lab
pip install -r requirements.txt
python3 satpass_lab.py
```

This opens `http://127.0.0.1:8765` with a built-in demo site and simulated pass so you can try it right away.

## Usage

1. **Add your site**: Click **+ Site**, enter your coordinates and antenna height, and choose a terrain/building source (OpenStreetMap, USGS LiDAR, or Flat Ground).
2. **Load a recording**: Click **+ Pass**, choose a `.ziq` or `.wav` recording (or point to your recordings folder), select the signal mode (METEOR LRPT, NOAA APT, or Generic), load a TLE, and run Doppler lock. Timestamps are parsed automatically from common SDR filenames or can be entered manually.
3. **Explore and tune**: Scrub the timeline or click any chart to inspect the pass in 3D. Use the **Tuning Lab** to compare antennas, adjust height, run **Auto-Fit**, and save defaults to your site.
4. **Predict and export**: Preview upcoming passes in 3D with the **Pass Predictor**, or export your horizon mask from the **Layers** menu.

## Tests

```bash
node --test tests/rf_model.test.mjs
python3 -m unittest discover -s tests -v
```

## License

MIT — see [`LICENSE`](LICENSE). Bundles Three.js r170 (MIT — see [`viewer/vendor/LICENSE.threejs`](viewer/vendor/LICENSE.threejs)).
