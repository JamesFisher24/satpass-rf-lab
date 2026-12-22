#!/usr/bin/env python3
"""Export 3D site & pass JSON bundles for SatPass RF Lab.

Modes:
  --demo       : generate deterministic synthetic suburban site + simulated
                 METEOR M2-3 pass (viewer_data/site_3d.json, passes/demo_meteor_m2-3.json)
  --flat-site  : generate a flat-ground site_3d.json (no LiDAR / FEMA required)
  --site-only  : build site_3d.json from real USGS 3DEP LiDAR + FEMA structures
  --pass-only  : build a pass JSON with 96-bin waterfall from a .ziq + CSV
"""

import argparse
import base64
import csv
import datetime
import json
import math
import os
import sys

import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from analyze_turnstile_pass import SGP4NearEarth, TLE_LINE1, TLE_LINE2, parse_tle

OUT_SITE_JSON = os.path.join(ROOT_DIR, "viewer_data", "site_3d.json")
OUT_PASS_JSON = os.path.join(ROOT_DIR, "passes", "demo_meteor_m2-3.json")

DEFAULT_SITE_NAME = "Demo Station (Synthetic Site)"
DEFAULT_LAT_DEG = 40.0
DEFAULT_LON_DEG = -88.0
DEFAULT_GROUND_FT = 700.0
DEFAULT_ANT_AGL_FT = 10.0
DEFAULT_FREQ_HZ = 137.9e6
M2FT = 3.280839895013123


def _load_config(config_path: str) -> dict:
    if not config_path or not os.path.isfile(config_path):
        return {}
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


def build_terrain_grid(e, n, z, c, z_ground, half_extent=360.0, grid_n=57):
    from scipy.spatial import cKDTree

    m = (c == 2) & (np.abs(e) <= half_extent + 20) & (np.abs(n) <= half_extent + 20)
    eg, ng, zg = e[m], n[m], z[m] - z_ground

    edges = np.linspace(-half_extent, half_extent, grid_n + 1)
    step = edges[1] - edges[0]

    grid = np.full((grid_n, grid_n), np.nan, dtype=float)
    ix = np.floor((eg + half_extent) / step).astype(int)
    iy = np.floor((ng + half_extent) / step).astype(int)
    valid = (ix >= 0) & (ix < grid_n) & (iy >= 0) & (iy < grid_n)
    ix, iy, zg_v = ix[valid], iy[valid], zg[valid]

    buckets = {}
    for x_i, y_i, val in zip(ix.tolist(), iy.tolist(), zg_v.tolist()):
        buckets.setdefault((y_i, x_i), []).append(val)
    for (y_i, x_i), vals in buckets.items():
        grid[y_i, x_i] = float(np.median(vals))

    nan_mask = np.isnan(grid)
    if np.any(nan_mask) and np.any(~nan_mask):
        gy, gx = np.where(~nan_mask)
        ny, nx = np.where(nan_mask)
        tree = cKDTree(np.column_stack([gx, gy]))
        _, nn = tree.query(np.column_stack([nx, ny]))
        grid[ny, nx] = grid[gy[nn], gx[nn]]

    return {
        "half_extent_ft": float(half_extent),
        "grid_n": int(grid_n),
        "z_rel_ft": [round(float(v), 2) for v in grid.ravel()],
    }


def downsample_veg(e, n, h_agl, max_pts, seed=42):
    rng = np.random.default_rng(seed)
    if len(e) > max_pts:
        idx = rng.choice(len(e), size=max_pts, replace=False)
        e, n, h_agl = e[idx], n[idx], h_agl[idx]
    out = np.empty(len(e) * 3, dtype=float)
    out[0::3] = np.round(e, 1)
    out[1::3] = np.round(n, 1)
    out[2::3] = np.round(h_agl, 1)
    return out.tolist()


def _make_rect_poly(cx, cy, w, d, rot_deg=0.0):
    hw, hd = w / 2.0, d / 2.0
    ang = math.radians(rot_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    corners = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd), (-hw, -hd)]
    return [[round(cx + x * ca - y * sa, 2), round(cy + x * sa + y * ca, 2)] for x, y in corners]


def _make_l_poly(cx, cy, w, d, notch_w, notch_d, rot_deg=0.0):
    hw, hd = w / 2.0, d / 2.0
    ang = math.radians(rot_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    pts = [
        (-hw, -hd),
        (hw, -hd),
        (hw, hd - notch_d),
        (hw - notch_w, hd - notch_d),
        (hw - notch_w, hd),
        (-hw, hd),
        (-hw, -hd),
    ]
    return [[round(cx + x * ca - y * sa, 2), round(cy + x * sa + y * ca, 2)] for x, y in pts]


def _sample_poly_boundary(poly_xy, step_ft=2.0):
    pts = []
    for i in range(len(poly_xy) - 1):
        x0, y0 = poly_xy[i]
        x1, y1 = poly_xy[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        n_steps = max(2, int(math.ceil(seg_len / step_ft)))
        for k in range(n_steps):
            t = k / n_steps
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return np.array(pts, dtype=float)


def _bin_horizon_arrays(az_deg, el_deg, f1_deg):
    el_out = np.zeros(360)
    f1_out = np.zeros(360)
    if len(az_deg) == 0:
        return el_out, f1_out
    bins = np.floor(az_deg).astype(int) % 360
    for a in range(360):
        sel = bins == a
        if not np.any(sel):
            continue
        el_out[a] = max(0.0, float(np.max(el_deg[sel])))
        f1_out[a] = max(0.0, float(np.max(f1_deg[sel])))
    return el_out, f1_out


def build_flat_site(out_site_json=OUT_SITE_JSON, site_name="Flat Ground Station",
                    lat_deg=DEFAULT_LAT_DEG, lon_deg=DEFAULT_LON_DEG,
                    ground_elev_ft=DEFAULT_GROUND_FT, ant_agl_ft=DEFAULT_ANT_AGL_FT,
                    freq_hz=DEFAULT_FREQ_HZ, half_extent_ft=360.0, grid_n=25):
    os.makedirs(os.path.dirname(os.path.abspath(out_site_json)), exist_ok=True)
    site_payload = {
        "site": {
            "name": site_name,
            "lat": round(float(lat_deg), 7),
            "lon": round(float(lon_deg), 7),
            "z_ground_ft": round(float(ground_elev_ft), 2),
            "default_ant_agl_ft": float(ant_agl_ft),
            "freq_hz": float(freq_hz),
            "overhead_canopy_p98_ft": 0.0,
        },
        "buildings": [],
        "trees_ext": [],
        "trees_overhead": [],
        "terrain": {
            "half_extent_ft": float(half_extent_ft),
            "grid_n": int(grid_n),
            "z_rel_ft": [0.0] * (grid_n * grid_n),
        },
        "horizon": {
            "az_deg": list(range(360)),
            "bldg_el": [0.0] * 360,
            "bldg_f1": [0.0] * 360,
            "all_el": [0.0] * 360,
            "all_f1": [0.0] * 360,
        },
    }
    with open(out_site_json, "w", encoding="utf-8") as f:
        json.dump(site_payload, f, separators=(",", ":"))
    print(f"Saved flat site {out_site_json} ({os.path.getsize(out_site_json):,} bytes)")
    return site_payload


def build_demo_site_and_pass(out_site_json=OUT_SITE_JSON, out_pass_json=OUT_PASS_JSON):
    """Deterministically generate a synthetic suburban site and simulated METEOR M2-3 pass."""
    from analyze_site_obstructions import ground_bounce_models

    rng = np.random.default_rng(20261220)
    lat_deg = DEFAULT_LAT_DEG
    lon_deg = DEFAULT_LON_DEG
    z_ground = DEFAULT_GROUND_FT
    ant_agl = DEFAULT_ANT_AGL_FT
    freq_hz = DEFAULT_FREQ_HZ
    lam_ft = (299792458.0 / freq_hz) * M2FT

    # 1. Gently undulating 57x57 terrain grid
    half_extent = 360.0
    grid_n = 57
    xs = np.linspace(-half_extent, half_extent, grid_n)
    ys = np.linspace(-half_extent, half_extent, grid_n)
    gx, gy = np.meshgrid(xs, ys)
    gz = 1.6 * np.sin(gx / 115.0) * np.cos(gy / 135.0) + 0.004 * gx - 0.002 * gy
    # Flatten slightly right around the shed
    center_blend = np.exp(-(gx * gx + gy * gy) / (65.0 * 65.0))
    gz = gz * (1.0 - center_blend)

    def terrain_z(px, py):
        val = 1.6 * math.sin(px / 115.0) * math.cos(py / 135.0) + 0.004 * px - 0.002 * py
        blend = math.exp(-(px * px + py * py) / (65.0 * 65.0))
        return val * (1.0 - blend)

    # 2. Twelve synthetic suburban buildings around the yard
    specs = [
        # (cx, cy, w, d, rot_deg, roof_med, roof_peak, sqfeet, is_l, nw, nd)
        (42,   -2,  34, 48,  -12, 22.0, 26.5, 1950, False, 0,  0),  # close East house
        (-62,  28,  46, 32,   8,  18.5, 24.0, 1620, False, 0,  0),  # West-Northwest house
        (70,   78,  48, 38,  -22, 20.5, 26.0, 2080, True,  18, 16), # NNE cluster
        (26,  125,  44, 34,   5,  21.0, 28.0, 2120, False, 0,  0),  # NNE farther house
        (-28, 148,  52, 34,  10,  19.0, 25.0, 1890, True,  20, 14), # North neighbor
        (135,  15,  38, 46,  -8,  22.5, 27.5, 2200, False, 0,  0),  # East street
        (118, -92,  46, 36,  14,  20.0, 25.5, 1810, False, 0,  0),  # SE neighbor
        (-12, -138, 50, 34,  -4,  18.0, 23.0, 1740, False, 0,  0),  # South neighbor
        (-115,-85,  42, 40,  18,  23.0, 29.0, 2310, True,  16, 16), # SW house
        (-168, 35,  36, 48,  -6,  19.5, 24.5, 1780, False, 0,  0),  # West house
        (195, 160,  54, 42,  28,  22.0, 27.0, 2460, False, 0,  0),  # NE block
        (-185,175,  48, 40, -15,  21.0, 26.0, 2150, False, 0,  0),  # NW block
    ]

    buildings_out = []
    bldg_az_list, bldg_el_list, bldg_f1_list = [], [], []
    for idx, (cx, cy, w, d, rot, rmed, rpeak, sqft, is_l, nw, nd) in enumerate(specs, start=1):
        poly = _make_l_poly(cx, cy, w, d, nw, nd, rot) if is_l else _make_rect_poly(cx, cy, w, d, rot)
        bpts = _sample_poly_boundary(poly, step_ft=2.0)
        z_base = terrain_z(cx, cy)
        dists = np.hypot(bpts[:, 0], bpts[:, 1])
        azs = np.degrees(np.arctan2(bpts[:, 0], bpts[:, 1])) % 360.0
        dz = (z_base + rpeak) - ant_agl
        els = np.degrees(np.arctan2(dz, np.maximum(dists, 1.0)))
        r_f1 = np.sqrt(lam_ft * np.maximum(dists, 1.0))
        f1s = np.degrees(np.arctan2(dz + 0.6 * r_f1, np.maximum(dists, 1.0)))

        bldg_az_list.append(azs)
        bldg_el_list.append(els)
        bldg_f1_list.append(f1s)

        ang_rad = np.radians(azs)
        az_ctr = math.degrees(math.atan2(float(np.mean(np.sin(ang_rad))), float(np.mean(np.cos(ang_rad))))) % 360.0
        d_az = ((azs - az_ctr + 180.0) % 360.0) - 180.0
        az_min = (az_ctr + float(np.min(d_az))) % 360.0
        az_max = (az_ctr + float(np.max(d_az))) % 360.0

        buildings_out.append({
            "id": 1000 + idx,
            "addr": f"Building {idx}",
            "occ_cls": "Residential",
            "prim_occ": "Single Family Dwelling",
            "sqfeet": float(sqft),
            "poly_xy": poly,
            "cx": round(float(cx), 1),
            "cy": round(float(cy), 1),
            "base_z_rel_ft": round(float(z_base), 2),
            "roof_med_ft": round(float(rmed), 1),
            "roof_peak_ft": round(float(rpeak), 1),
            "min_dist_ft": round(float(np.min(dists)), 1),
            "ctr_dist_ft": round(float(math.hypot(cx, cy)), 1),
            "az_ctr": round(az_ctr, 1),
            "az_min": round(az_min, 1),
            "az_max": round(az_max, 1),
            "el_max_deg": round(max(0.0, float(np.max(els))), 1),
            "el_f1_max_deg": round(max(0.0, float(np.max(f1s))), 1),
        })

    buildings_out.sort(key=lambda b: b["el_max_deg"], reverse=True)

    # 3. Synthetic tree canopy point clouds (external + overhead)
    tree_specs = [
        # (e, n, crown_radius_ft, base_h, top_h, count)
        (48,   92,  22, 16, 48, 520),
        (22,   72,  16, 14, 42, 420),
        (95,  140,  28, 18, 52, 560),
        (-38,  88,  20, 14, 40, 420),
        (-102, 118, 26, 16, 49, 480),
        (165,  72,  28, 18, 48, 460),
        (178, -55,  25, 16, 46, 440),
        (82, -165,  30, 18, 50, 460),
        (-65,-140,  24, 14, 42, 420),
        (-148,-160, 32, 18, 52, 460),
        (-198, -22, 26, 15, 44, 420),
        (-228, 108, 30, 16, 48, 420),
        (242,  20,  28, 14, 46, 400),
        (258, -145, 32, 18, 50, 420),
        (12,  238,  34, 16, 48, 460),
        (-125, 252, 32, 16, 46, 420),
        (142, 248,  30, 18, 50, 420),
        (-25, -248, 34, 16, 46, 400),
    ]
    te_e, te_n, te_h = [], [], []
    for cx, cy, cr, h0, h1, cnt in tree_specs:
        r_pt = cr * np.sqrt(rng.uniform(0.0, 1.0, cnt))
        th = rng.uniform(0.0, 2.0 * math.pi, cnt)
        px = cx + r_pt * np.cos(th)
        py = cy + r_pt * np.sin(th)
        # Rounded dome profile
        frac = np.clip(1.0 - (r_pt / cr) ** 2, 0.0, 1.0)
        z_mid = 0.5 * (h0 + h1)
        z_half = 0.5 * (h1 - h0) * np.sqrt(frac)
        ph = z_mid + rng.uniform(-1.0, 1.0, cnt) * z_half
        te_e.append(px)
        te_n.append(py)
        te_h.append(ph)

    te_e = np.concatenate(te_e)
    te_n = np.concatenate(te_n)
    te_h = np.concatenate(te_h)
    r_ext = np.hypot(te_e, te_n)
    m_keep_ext = (r_ext > 35.0) & (r_ext <= 360.0) & (te_h > 3.5)
    te_e, te_n, te_h = te_e[m_keep_ext], te_n[m_keep_ext], te_h[m_keep_ext]

    # Overhead canopy near the shed
    ov_cnt = 600
    ov_r = 28.0 * np.sqrt(rng.uniform(0.0, 1.0, ov_cnt))
    ov_th = rng.uniform(0.0, 2.0 * math.pi, ov_cnt)
    ov_e = ov_r * np.cos(ov_th) - 6.0
    ov_n = ov_r * np.sin(ov_th) + 8.0
    ov_h = rng.uniform(22.0, 48.0, ov_cnt)

    # 4. Accurate 360° horizon arrays matching the synthetic geometry
    all_bldg_az = np.concatenate(bldg_az_list)
    all_bldg_el = np.concatenate(bldg_el_list)
    all_bldg_f1 = np.concatenate(bldg_f1_list)
    bldg_el_hz, bldg_f1_hz = _bin_horizon_arrays(all_bldg_az, all_bldg_el, all_bldg_f1)

    t_r = np.hypot(te_e, te_n)
    t_az = np.degrees(np.arctan2(te_e, te_n)) % 360.0
    t_el = np.degrees(np.arctan2(te_h - ant_agl, np.maximum(t_r, 1.0)))
    t_rf1 = np.sqrt(lam_ft * np.maximum(t_r, 1.0))
    t_f1 = np.degrees(np.arctan2(te_h - ant_agl + 0.6 * t_rf1, np.maximum(t_r, 1.0)))

    comb_az = np.concatenate([all_bldg_az, t_az])
    comb_el = np.concatenate([all_bldg_el, t_el])
    comb_f1 = np.concatenate([all_bldg_f1, t_f1])
    all_el_hz, all_f1_hz = _bin_horizon_arrays(comb_az, comb_el, comb_f1)

    site_payload = {
        "site": {
            "name": DEFAULT_SITE_NAME,
            "lat": round(lat_deg, 7),
            "lon": round(lon_deg, 7),
            "z_ground_ft": round(z_ground, 2),
            "default_ant_agl_ft": float(ant_agl),
            "freq_hz": float(freq_hz),
            "overhead_canopy_p98_ft": round(float(np.percentile(ov_h, 98)), 1),
        },
        "buildings": buildings_out,
        "trees_ext": downsample_veg(te_e, te_n, te_h, max_pts=8000, seed=42),
        "trees_overhead": downsample_veg(ov_e, ov_n, ov_h, max_pts=600, seed=7),
        "terrain": {
            "half_extent_ft": float(half_extent),
            "grid_n": int(grid_n),
            "z_rel_ft": [round(float(v), 2) for v in gz.ravel()],
        },
        "horizon": {
            "az_deg": list(range(360)),
            "bldg_el": [round(float(v), 1) for v in bldg_el_hz],
            "bldg_f1": [round(float(v), 1) for v in bldg_f1_hz],
            "all_el": [round(float(v), 1) for v in all_el_hz],
            "all_f1": [round(float(v), 1) for v in all_f1_hz],
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_site_json)), exist_ok=True)
    with open(out_site_json, "w", encoding="utf-8") as f:
        json.dump(site_payload, f, separators=(",", ":"))
    print(
        f"Saved demo site {out_site_json} ({os.path.getsize(out_site_json):,} bytes): "
        f"{len(buildings_out)} bldgs, {len(site_payload['trees_ext'])//3} tree pts"
    )

    # 5. Deterministic simulated METEOR M2-3 pass from fallback TLE epoch
    sat = SGP4NearEarth(**parse_tle(TLE_LINE1, TLE_LINE2))
    alt_km = (z_ground + ant_agl) / M2FT / 1000.0
    t_search0 = datetime.datetime(2026, 12, 20, 18, 0, 0, tzinfo=datetime.timezone.utc)

    best_pass = None
    cur = []
    for k in range(48 * 360 + 1):  # 48 h at 10 s step
        dt = t_search0 + datetime.timedelta(seconds=k * 10)
        az, el, dist_km, dop = sat.az_el_range_doppler(dt, lat_deg, lon_deg, alt_km, freq_hz)
        if el >= 3.0:
            cur.append((dt, el))
        elif cur:
            max_el = max(x[1] for x in cur)
            if 35.0 <= max_el <= 60.0 and len(cur) >= 30:
                best_pass = (cur[0][0], cur[-1][0], max_el)
                break
            cur = []
    if best_pass is None:
        # Fallback: pick highest pass >= 25 deg if none in 35..60
        cur = []
        candidates = []
        for k in range(48 * 360 + 1):
            dt = t_search0 + datetime.timedelta(seconds=k * 10)
            _, el, _, _ = sat.az_el_range_doppler(dt, lat_deg, lon_deg, alt_km, freq_hz)
            if el >= 3.0:
                cur.append((dt, el))
            elif cur:
                candidates.append((cur[0][0], cur[-1][0], max(x[1] for x in cur)))
                cur = []
        best_pass = max(candidates, key=lambda x: x[2])

    t_start, t_end, _ = best_pass
    n_sec = int((t_end - t_start).total_seconds()) + 1
    utcs_dt = [t_start + datetime.timedelta(seconds=s) for s in range(n_sec)]

    az_arr = np.zeros(n_sec)
    el_arr = np.zeros(n_sec)
    rng_arr = np.zeros(n_sec)
    dop_arr = np.zeros(n_sec)
    for i, dt in enumerate(utcs_dt):
        az_arr[i], el_arr[i], rng_arr[i], dop_arr[i] = sat.az_el_range_doppler(
            dt, lat_deg, lon_deg, alt_km, freq_hz
        )

    tca_idx = int(np.argmin(rng_arr))
    r_tca = float(rng_arr[tca_idx])
    fspl = 20.0 * np.log10(rng_arr / r_tca)

    # Simulate realistic turnstile ground-bounce pattern + obstruction attenuation
    _, _, _, soil_pat = ground_bounce_models(el_arr, h_ft=ant_agl)
    model_db = 20.0 * np.log10(np.maximum(soil_pat, 1e-4))
    model_db = model_db - np.max(model_db) + 17.2

    az_idx = np.floor(az_arr).astype(int) % 360
    b_el = bldg_el_hz[az_idx]
    b_f1 = bldg_f1_hz[az_idx]
    a_el = all_el_hz[az_idx]
    a_f1 = all_f1_hz[az_idx]

    atten = np.zeros(n_sec)
    for i in range(n_sec):
        if el_arr[i] < b_el[i]:
            atten[i] += 7.5
        elif el_arr[i] < a_el[i]:
            atten[i] += 3.8
        elif el_arr[i] < b_f1[i]:
            atten[i] += 1.6
        elif el_arr[i] < a_f1[i]:
            atten[i] += 0.9

    noise_sim = rng.normal(0.0, 0.42, size=n_sec)
    rel_gain = model_db - atten + noise_sim
    snr_db = rel_gain - fspl
    noise_db = 47.0 + rng.normal(0.0, 0.18, size=n_sec)
    peak_idx = int(np.argmax(snr_db))
    lo_offset_hz = -2150.0
    dop_shifted = dop_arr + lo_offset_hz

    # Synthesize realistic 96-bin uint8 RF waterfall tracking the Doppler curve
    n_bins = 96
    f_min_hz, f_max_hz = -120000.0, 120000.0
    db_min, db_max = -4.0, 22.0
    bin_centers = np.linspace(f_min_hz, f_max_hz, n_bins)
    wf_db = rng.normal(0.0, 0.55, size=(n_sec, n_bins))
    for i in range(n_sec):
        fc = dop_shifted[i]
        # LRPT flat-top ~72 kHz wide with raised-cosine-like rolloff
        dist = np.abs(bin_centers - fc)
        shape = 1.0 / (1.0 + np.exp((dist - 36000.0) / 3500.0))
        sig_lin = max(0.0, 10.0 ** (snr_db[i] / 10.0) - 1.0)
        wf_db[i] = 10.0 * np.log10(np.maximum(1.0 + sig_lin * shape, 1e-3)) + rng.normal(0.0, 0.45, size=n_bins)

    # Add a subtle narrow local RFI spur around +85 kHz for realism
    spur_idx = int(np.argmin(np.abs(bin_centers - 85000.0)))
    wf_db[:, spur_idx] += rng.uniform(3.0, 6.0, size=n_sec)

    u8 = np.clip(np.round((wf_db - db_min) / (db_max - db_min) * 255.0), 0, 255).astype(np.uint8)
    waterfall = {
        "n_bins": n_bins,
        "n_sec": n_sec,
        "f_min_khz": round(f_min_hz / 1000.0, 1),
        "f_max_khz": round(f_max_hz / 1000.0, 1),
        "db_min": float(db_min),
        "db_max": float(db_max),
        "data_b64": base64.b64encode(u8.tobytes()).decode("ascii"),
    }

    pass_payload = {
        "id": "demo_meteor_m2-3",
        "label": f"DEMO METEOR M2-3 · Simulated ({float(np.max(el_arr)):.0f}° Max)",
        "sat_name": "METEOR M2-3 (Simulated)",
        "ziq_file": "(synthetic demo data)",
        "tag": "Demo",
        "notes": "Synthetic pass generated by build_viewer_data.py --demo for offline exploration.",
        "tle_line1": TLE_LINE1,
        "tle_line2": TLE_LINE2,
        "freq_hz": float(freq_hz),
        "utc_start": utcs_dt[0].isoformat(),
        "utc_end": utcs_dt[-1].isoformat(),
        "duration_s": n_sec,
        "doppler_rms_hz": 4.2,
        "lo_offset_hz": lo_offset_hz,
        "max_el_deg": round(float(np.max(el_arr)), 1),
        "peak_snr_db": round(float(snr_db[peak_idx]), 2),
        "peak_rel_gain_db": round(float(rel_gain[peak_idx]), 2),
        "peak_sec": int(peak_idx),
        "peak_az_deg": round(float(az_arr[peak_idx]), 1),
        "peak_el_deg": round(float(el_arr[peak_idx]), 1),
        "tca_sec": int(tca_idx),
        "tca_az_deg": round(float(az_arr[tca_idx]), 1),
        "tca_el_deg": round(float(el_arr[tca_idx]), 1),
        "color": "#38bdf8",
        "sec": list(range(n_sec)),
        "utc": [dt.isoformat() for dt in utcs_dt],
        "az": [round(float(v), 2) for v in az_arr],
        "el": [round(float(v), 2) for v in el_arr],
        "range_km": [round(float(v), 1) for v in rng_arr],
        "doppler_hz": [round(float(v), 1) for v in dop_shifted],
        "fspl_rel": [round(float(v), 2) for v in fspl],
        "snr_db": [round(float(v), 2) for v in snr_db],
        "noise_db": [round(float(v), 2) for v in noise_db],
        "rel_gain_db": [round(float(v), 2) for v in rel_gain],
        "bldg_el": [round(float(v), 1) for v in b_el],
        "bldg_f1": [round(float(v), 1) for v in b_f1],
        "all_el": [round(float(v), 1) for v in a_el],
        "all_f1": [round(float(v), 1) for v in a_f1],
        "waterfall": waterfall,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_pass_json)), exist_ok=True)
    with open(out_pass_json, "w", encoding="utf-8") as f:
        json.dump(pass_payload, f, separators=(",", ":"))
    print(
        f"Saved demo pass {out_pass_json} ({os.path.getsize(out_pass_json):,} bytes): "
        f"{n_sec} s, max El {pass_payload['max_el_deg']}°, start {utcs_dt[0].isoformat()}"
    )


def build_site(ept_dir, fema_json, out_site_json, site_name, ant_lat_deg, ant_lon_deg,
               ant_agl_ft=DEFAULT_ANT_AGL_FT, freq_hz=DEFAULT_FREQ_HZ,
               shed_exclude_ft=15.0, anonymize=False):
    from analyze_site_obstructions import (
        join_buildings_with_lidar,
        load_fema_buildings,
        load_lidar_points,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_site_json)), exist_ok=True)
    e, n, z, c, n_nodes = load_lidar_points(ept_dir, ant_lat_deg, ant_lon_deg)
    r = np.hypot(e, n)
    z_ground = float(np.median(z[(c == 2) & (r <= 30.0)]))
    z_ant = z_ground + ant_agl_ft
    h_agl = z - z_ground

    print(f"Loaded {len(e):,} LiDAR points from {n_nodes} EPT nodes; z_ground={z_ground:.2f} ft")

    # Distant horizon excludes immediate overhanging branches while keeping Class 6 buildings down to shed_exclude_ft.
    veg_hz_r_min = 35.0
    az_all = np.degrees(np.arctan2(e, n)) % 360.0
    el_all_pts = np.degrees(np.arctan2(z - z_ant, np.maximum(r, 0.1)))
    lam_ft = (299792458.0 / freq_hz) * M2FT
    r_f1_pts = np.sqrt(lam_ft * np.maximum(r, 0.1))
    f1_all_pts = np.degrees(np.arctan2(z - z_ant + 0.6 * r_f1_pts, np.maximum(r, 0.1)))

    m_hz_bldg = (r >= shed_exclude_ft) & (c == 6)
    m_hz_all = m_hz_bldg | (
        (r >= veg_hz_r_min) & (np.isin(c, [3, 4, 5]) | ((c == 1) & (h_agl > 8.0)))
    )

    def bin_horizon(mask):
        el_out = np.zeros(360)
        f1_out = np.zeros(360)
        bins = np.floor(az_all[mask]).astype(int) % 360
        em, fm = el_all_pts[mask], f1_all_pts[mask]
        for a in range(360):
            sel = bins == a
            cnt = int(np.sum(sel))
            if cnt == 0:
                continue
            k = -3 if cnt >= 5 else -1
            el_out[a] = max(0.0, float(np.sort(em[sel])[k]))
            f1_out[a] = max(0.0, float(np.sort(fm[sel])[k]))
        return el_out, f1_out

    bldg_el_hz, bldg_f1_hz = bin_horizon(m_hz_bldg)
    all_el_hz, all_f1_hz = bin_horizon(m_hz_all)
    bldgs_raw = load_fema_buildings(fema_json, ant_lat_deg, ant_lon_deg)
    bldgs_joined = join_buildings_with_lidar(bldgs_raw, e, n, z, c, z_ground, z_ant)

    buildings_out = []
    for idx, b in enumerate(bldgs_joined, start=1):
        if b["ctr_dist_ft"] > 380.0:
            continue
        poly = [[round(float(px), 2), round(float(py), 2)] for px, py in b["poly_xy"]]
        addr = f"Building #{idx}" if anonymize else (b["addr"] or f"BUILD_{b['build_id']}")
        buildings_out.append({
            "id": int(b["build_id"]) if (b["build_id"] is not None and not anonymize) else idx,
            "addr": addr,
            "occ_cls": b["occ_cls"],
            "prim_occ": b["prim_occ"],
            "sqfeet": round(float(b["sqfeet"]), 0),
            "poly_xy": poly,
            "cx": round(float(b["cx"]), 1),
            "cy": round(float(b["cy"]), 1),
            "base_z_rel_ft": round(float(b["zg_loc_ft"] - z_ground), 2),
            "roof_med_ft": round(float(b["roof_med_ft"]), 1),
            "roof_peak_ft": round(float(b["roof_peak_ft"]), 1),
            "min_dist_ft": round(float(b["min_dist_ft"]), 1),
            "ctr_dist_ft": round(float(b["ctr_dist_ft"]), 1),
            "az_ctr": round(float(b["az_ctr_deg"]), 1),
            "az_min": round(float(b["az_min_deg"]), 1),
            "az_max": round(float(b["az_max_deg"]), 1),
            "el_max_deg": round(float(b["el_max_deg"]), 1),
            "el_f1_max_deg": round(float(b["el_f1_max_deg"]), 1),
        })

    veg_mask = np.isin(c, [3, 4, 5]) | ((c == 1) & (h_agl > 8.0))
    m_ext = veg_mask & (r > veg_hz_r_min) & (r <= 360.0) & (h_agl > 3.5)
    m_ovr = np.isin(c, [1, 4, 5]) & (r <= veg_hz_r_min) & (h_agl > 10.0)

    trees_ext = downsample_veg(e[m_ext], n[m_ext], h_agl[m_ext], max_pts=40000, seed=42)
    trees_overhead = downsample_veg(e[m_ovr], n[m_ovr], h_agl[m_ovr], max_pts=2500, seed=7)
    terrain = build_terrain_grid(e, n, z, c, z_ground, half_extent=360.0, grid_n=57)

    site_payload = {
        "site": {
            "name": site_name,
            "lat": round(float(ant_lat_deg), 7),
            "lon": round(float(ant_lon_deg), 7),
            "z_ground_ft": round(z_ground, 2),
            "default_ant_agl_ft": float(ant_agl_ft),
            "freq_hz": float(freq_hz),
            "overhead_canopy_p98_ft": round(float(np.percentile(h_agl[m_ovr], 98)), 1) if np.any(m_ovr) else 0.0,
        },
        "buildings": buildings_out,
        "trees_ext": trees_ext,
        "trees_overhead": trees_overhead,
        "terrain": terrain,
        "horizon": {
            "az_deg": list(range(360)),
            "bldg_el": [round(float(v), 1) for v in bldg_el_hz],
            "bldg_f1": [round(float(v), 1) for v in bldg_f1_hz],
            "all_el": [round(float(v), 1) for v in all_el_hz],
            "all_f1": [round(float(v), 1) for v in all_f1_hz],
        },
    }

    with open(out_site_json, "w", encoding="utf-8") as f:
        json.dump(site_payload, f, separators=(",", ":"))
    print(
        f"Saved {out_site_json} ({os.path.getsize(out_site_json):,} bytes): "
        f"{len(buildings_out)} bldgs, {len(trees_ext)//3} ext tree pts, {len(trees_overhead)//3} overhead pts"
    )


def build_pass(ziq_path, pass_csv, site_json, out_pass_json, label=None, tag="Baseline", notes="",
               lo_offset_hz=0.0):
    import analyze_turnstile_pass as atp
    from turnstile_studio import build_waterfall_b64, sanitize_pass_id

    os.makedirs(os.path.dirname(os.path.abspath(out_pass_json)), exist_ok=True)
    with open(site_json, encoding="utf-8") as f:
        site_data = json.load(f)
    site = site_data["site"]
    lat_deg = float(site["lat"])
    lon_deg = float(site["lon"])
    z_ground = float(site["z_ground_ft"])
    ant_agl = float(site.get("default_ant_agl_ft", DEFAULT_ANT_AGL_FT))
    freq_hz = float(site.get("freq_hz", DEFAULT_FREQ_HZ))
    horizon = site_data["horizon"]
    alt_km = (z_ground + ant_agl) / M2FT / 1000.0

    print(f"Scanning {os.path.basename(ziq_path)} for 96-bin RF waterfall...")
    _hdr, _dur_s, freqs, psds, _clips, _crec = atp.scan_ziq(ziq_path)
    noise_m = ((freqs >= -320000.0) & (freqs <= -230000.0)) | ((freqs >= 200000.0) & (freqs <= 320000.0))
    n_est = np.median(psds[:, noise_m], axis=1)
    waterfall = build_waterfall_b64(freqs, psds, n_est, n_bins=96)
    print(f"Waterfall baked: {waterfall['n_sec']}x{waterfall['n_bins']}, b64 len={len(waterfall['data_b64']):,}")

    sat = SGP4NearEarth(**parse_tle(TLE_LINE1, TLE_LINE2))
    rows = []
    with open(pass_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dt = datetime.datetime.fromisoformat(row["utc_iso"])
            az, el, rng, dop = sat.az_el_range_doppler(dt, lat_deg, lon_deg, alt_km, freq_hz)
            rows.append({
                "sec": int(row["sec"]),
                "utc": dt.isoformat(),
                "az": az,
                "el": el,
                "range_km": rng,
                "doppler_hz": dop + lo_offset_hz,
                "snr_db": float(row["snr_inband_db"]),
                "noise_db": float(row["noise_floor_db"]),
            })

    rngs = np.array([x["range_km"] for x in rows])
    tca_idx = int(np.argmin(rngs))
    r_tca = float(rngs[tca_idx])
    peak_idx = int(np.argmax([x["snr_db"] for x in rows]))

    secs, utcs, azs, els, rng_out, fspls, dops = [], [], [], [], [], [], []
    snrs, noises, rel_gains = [], [], []
    bldg_els, bldg_f1s, all_els, all_f1s = [], [], [], []
    for x in rows:
        fspl = 20.0 * math.log10(x["range_km"] / r_tca)
        rg = x["snr_db"] + fspl
        ai = int(math.floor(x["az"])) % 360
        secs.append(x["sec"])
        utcs.append(x["utc"])
        azs.append(round(x["az"], 2))
        els.append(round(x["el"], 2))
        rng_out.append(round(x["range_km"], 1))
        dops.append(round(x["doppler_hz"], 1))
        fspls.append(round(fspl, 2))
        snrs.append(round(x["snr_db"], 2))
        noises.append(round(x["noise_db"], 2))
        rel_gains.append(round(rg, 2))
        bldg_els.append(float(horizon["bldg_el"][ai]))
        bldg_f1s.append(float(horizon["bldg_f1"][ai]))
        all_els.append(float(horizon["all_el"][ai]))
        all_f1s.append(float(horizon["all_f1"][ai]))

    pass_id = sanitize_pass_id(os.path.splitext(os.path.basename(out_pass_json))[0])
    pass_label = label or f"METEOR M2-3 · {utcs[0][:16].replace('T', ' ')} UTC (Max {float(max(els)):.0f}°)"

    pass_payload = {
        "id": pass_id,
        "label": pass_label,
        "sat_name": "METEOR M2-3 (NORAD 57166)",
        "ziq_file": os.path.basename(ziq_path),
        "tag": tag,
        "notes": notes,
        "tle_line1": TLE_LINE1,
        "tle_line2": TLE_LINE2,
        "freq_hz": float(freq_hz),
        "utc_start": utcs[0],
        "utc_end": utcs[-1],
        "duration_s": len(secs),
        "doppler_rms_hz": 0.0,
        "lo_offset_hz": float(lo_offset_hz),
        "max_el_deg": round(float(max(els)), 1),
        "peak_snr_db": round(float(snrs[peak_idx]), 2),
        "peak_rel_gain_db": round(float(rel_gains[peak_idx]), 2),
        "peak_sec": int(secs[peak_idx]),
        "peak_az_deg": round(float(azs[peak_idx]), 1),
        "peak_el_deg": round(float(els[peak_idx]), 1),
        "tca_sec": int(secs[tca_idx]),
        "tca_az_deg": round(float(azs[tca_idx]), 1),
        "tca_el_deg": round(float(els[tca_idx]), 1),
        "color": "#38bdf8",
        "sec": secs,
        "utc": utcs,
        "az": azs,
        "el": els,
        "range_km": rng_out,
        "doppler_hz": dops,
        "fspl_rel": fspls,
        "snr_db": snrs,
        "noise_db": noises,
        "rel_gain_db": rel_gains,
        "bldg_el": bldg_els,
        "bldg_f1": bldg_f1s,
        "all_el": all_els,
        "all_f1": all_f1s,
        "waterfall": waterfall,
    }

    with open(out_pass_json, "w", encoding="utf-8") as f:
        json.dump(pass_payload, f, separators=(",", ":"))
    print(f"Saved {out_pass_json} ({os.path.getsize(out_pass_json):,} bytes): {len(secs)} pts")


def main():
    ap = argparse.ArgumentParser(description="Build 3D site & pass JSON data for SatPass RF Lab.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Generate deterministic synthetic demo site + pass")
    mode.add_argument("--flat-site", action="store_true", help="Generate flat-ground site_3d.json (no LiDAR required)")
    mode.add_argument("--site-only", action="store_true", help="Build site_3d.json from real LiDAR + FEMA data")
    mode.add_argument("--pass-only", action="store_true", help="Build pass JSON from a .ziq + correlation CSV")

    ap.add_argument("--config", default=None, help="Path to site_config.json")
    ap.add_argument("--ept-dir", default=None, help="Directory with USGS EPT .laz nodes")
    ap.add_argument("--fema-json", default=None, help="Path to FEMA structures JSON")
    ap.add_argument("--site-name", default=None, help="Display name for station")
    ap.add_argument("--lat", type=float, default=None, help="Station latitude (deg)")
    ap.add_argument("--lon", type=float, default=None, help="Station longitude (deg)")
    ap.add_argument("--ground-elev-ft", type=float, default=None, help="Ground elevation (ft)")
    ap.add_argument("--ant-agl", type=float, default=None, help="Antenna height AGL (ft)")
    ap.add_argument("--freq-mhz", type=float, default=None, help="RF frequency (MHz)")
    ap.add_argument("--anonymize", action="store_true", help="Replace real street addresses with Building #N")

    ap.add_argument("--ziq", default=None, help="Path to .ziq recording (for --pass-only)")
    ap.add_argument("--pass-csv", default=None, help="Path to pass_correlation.csv (for --pass-only)")
    ap.add_argument("--site-json", default=OUT_SITE_JSON, help="Path to site_3d.json (for --pass-only)")
    ap.add_argument("--out-site", default=OUT_SITE_JSON, help="Output path for site_3d.json")
    ap.add_argument("--out-pass", default=OUT_PASS_JSON, help="Output path for pass JSON")
    ap.add_argument("--label", default=None, help="Pass display label")
    ap.add_argument("--tag", default="Baseline", help="Pass hardware tag")
    ap.add_argument("--notes", default="", help="Pass notes")
    ap.add_argument("--lo-offset-hz", type=float, default=0.0, help="LO frequency offset (Hz)")

    args = ap.parse_args()
    cfg = _load_config(args.config)

    site_name = args.site_name or cfg.get("site_name", DEFAULT_SITE_NAME)
    lat_deg = args.lat if args.lat is not None else float(cfg.get("lat_deg", DEFAULT_LAT_DEG))
    lon_deg = args.lon if args.lon is not None else float(cfg.get("lon_deg", DEFAULT_LON_DEG))
    ground_ft = args.ground_elev_ft if args.ground_elev_ft is not None else float(cfg.get("ground_elev_ft", DEFAULT_GROUND_FT))
    ant_agl = args.ant_agl if args.ant_agl is not None else float(cfg.get("ant_agl_ft", DEFAULT_ANT_AGL_FT))
    freq_hz = (args.freq_mhz * 1e6) if args.freq_mhz is not None else float(cfg.get("freq_hz", DEFAULT_FREQ_HZ))

    if args.demo:
        build_demo_site_and_pass(out_site_json=args.out_site, out_pass_json=args.out_pass)
    elif args.flat_site:
        build_flat_site(
            out_site_json=args.out_site,
            site_name=site_name if (args.site_name or "site_name" in cfg) else "Flat Ground Station",
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            ground_elev_ft=ground_ft,
            ant_agl_ft=ant_agl,
            freq_hz=freq_hz,
        )
    elif args.site_only:
        ept_dir = args.ept_dir or cfg.get("ept_dir", os.path.join(ROOT_DIR, "local", "ept_nodes"))
        fema_json = args.fema_json or cfg.get("fema_json", os.path.join(ROOT_DIR, "local", "fema_structures.json"))
        shed_excl = float(cfg.get("shed_exclude_ft", 15.0))
        build_site(
            ept_dir=ept_dir,
            fema_json=fema_json,
            out_site_json=args.out_site,
            site_name=site_name,
            ant_lat_deg=lat_deg,
            ant_lon_deg=lon_deg,
            ant_agl_ft=ant_agl,
            freq_hz=freq_hz,
            shed_exclude_ft=shed_excl,
            anonymize=args.anonymize,
        )
    elif args.pass_only:
        if not args.ziq or not args.pass_csv:
            ap.error("--pass-only requires both --ziq and --pass-csv")
        build_pass(
            ziq_path=args.ziq,
            pass_csv=args.pass_csv,
            site_json=args.site_json,
            out_pass_json=args.out_pass,
            label=args.label,
            tag=args.tag,
            notes=args.notes,
            lo_offset_hz=args.lo_offset_hz,
        )


if __name__ == "__main__":
    main()
