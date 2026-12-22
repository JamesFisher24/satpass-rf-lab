#!/usr/bin/env python3
"""Combine USGS 3DEP LiDAR, FEMA USA Structures footprints, and satellite RF data.

Evaluates 360-degree building & tree horizon obstructions, First Fresnel Zone
clearance, and the no-reflector ground-bounce model around a configurable
antenna site.
"""

import argparse
import csv
import datetime
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath
import numpy as np

# Reuse SGP4 propagator and TLE parser from the pass analysis script
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from analyze_turnstile_pass import SGP4NearEarth, TLE_LINE1, TLE_LINE2, parse_tle

# ---------------------------------------------------------------------------
# Paths & Constants (override via CLI flags or site_config.json)
# ---------------------------------------------------------------------------
EPT_DIR = os.path.join(ROOT_DIR, "local", "ept_nodes")
FEMA_JSON = os.path.join(ROOT_DIR, "local", "fema_structures.json")
PASS_CSV = os.path.join(ROOT_DIR, "pass_correlation.csv")

OUT_CSV = os.path.join(ROOT_DIR, "site_horizon_profile.csv")
OUT_PNG = os.path.join(ROOT_DIR, "site_obstruction_analysis.png")

SITE_NAME = "Ground Station"
ANT_LAT_DEG = 40.0
ANT_LON_DEG = -88.0
ANT_AGL_FT = 10.0

FREQ_HZ = 137.9e6
C_MPS = 299792458.0
LAMBDA_M = C_MPS / FREQ_HZ
M2FT = 3.280839895013123
LAMBDA_FT = LAMBDA_M * M2FT

R_EARTH_3857 = 6378137.0
MAX_RADIUS_FT = 500.0
SHED_EXCLUDE_FT = 15.0                             # exclude immediate structure/canopy from distant horizon


# ---------------------------------------------------------------------------
# Coordinate helpers (EPSG:3857 local true ENU in feet)
# ---------------------------------------------------------------------------
def ll_to_3857(lat_deg, lon_deg):
    x = R_EARTH_3857 * np.radians(lon_deg)
    y = R_EARTH_3857 * np.log(np.tan(math.pi / 4.0 + np.radians(lat_deg) / 2.0))
    return x, y


AX0, AY0 = ll_to_3857(ANT_LAT_DEG, ANT_LON_DEG)
COS_LAT0 = math.cos(math.radians(ANT_LAT_DEG))


def ll_to_local_ft(lat_deg, lon_deg, origin_lat=None, origin_lon=None):
    lat0 = ANT_LAT_DEG if origin_lat is None else origin_lat
    lon0 = ANT_LON_DEG if origin_lon is None else origin_lon
    ax0, ay0 = ll_to_3857(lat0, lon0)
    cos_lat0 = math.cos(math.radians(lat0))
    x, y = ll_to_3857(lat_deg, lon_deg)
    return (x - ax0) * cos_lat0 * M2FT, (y - ay0) * cos_lat0 * M2FT


def load_lidar_points(ept_dir=None, ant_lat_deg=None, ant_lon_deg=None, max_radius_ft=MAX_RADIUS_FT):
    try:
        import laspy
    except ImportError as exc:
        raise ImportError(
            "Install optional LiDAR support with: pip install \"laspy[lazrs]\""
        ) from exc

    ept_dir = ept_dir or EPT_DIR
    lat0 = ANT_LAT_DEG if ant_lat_deg is None else ant_lat_deg
    lon0 = ANT_LON_DEG if ant_lon_deg is None else ant_lon_deg
    ax0, ay0 = ll_to_3857(lat0, lon0)
    cos_lat0 = math.cos(math.radians(lat0))

    nodes = sorted(glob.glob(os.path.join(ept_dir, "*.laz")))
    if not nodes:
        raise FileNotFoundError(f"No .laz nodes found in {ept_dir}")

    es, ns, zs, cs = [], [], [], []
    for p in nodes:
        las = laspy.read(p)
        x = np.asarray(las.x)
        y = np.asarray(las.y)
        z = np.asarray(las.z) * M2FT  # EPSG:3857 EPT stores Z in meters
        c = np.asarray(las.classification)

        e = (x - ax0) * cos_lat0 * M2FT
        n = (y - ay0) * cos_lat0 * M2FT
        m = (e * e + n * n) <= max_radius_ft**2
        if np.any(m):
            es.append(e[m])
            ns.append(n[m])
            zs.append(z[m])
            cs.append(c[m])

    e = np.concatenate(es)
    n = np.concatenate(ns)
    z = np.concatenate(zs)
    c = np.concatenate(cs)

    # Filter ASPRS noise classes (7, 18) and ground-relative elevation outliers
    gnd_m = (c == 2) & (~np.isin(c, [7, 18]))
    z_med = float(np.median(z[gnd_m])) if np.any(gnd_m) else float(np.median(z))
    keep = (~np.isin(c, [7, 18])) & (z >= z_med - 250.0) & (z <= z_med + 500.0)
    return e[keep], n[keep], z[keep], c[keep], len(nodes)


def load_fema_buildings(fema_json=None, ant_lat_deg=None, ant_lon_deg=None):
    fema_json = fema_json or FEMA_JSON
    lat0 = ANT_LAT_DEG if ant_lat_deg is None else ant_lat_deg
    lon0 = ANT_LON_DEG if ant_lon_deg is None else ant_lon_deg
    with open(fema_json, encoding="utf-8") as f:
        d = json.load(f)
    bldgs = []
    for feat in d.get("features", []):
        attrs = feat.get("attributes", {})
        rings = feat.get("geometry", {}).get("rings", [])
        if not rings:
            continue
        ring = np.array(rings[0], dtype=float)  # (lon, lat)
        ex, ny = ll_to_local_ft(ring[:, 1], ring[:, 0], origin_lat=lat0, origin_lon=lon0)
        poly_xy = np.column_stack([ex, ny])
        bldgs.append({
            "build_id": attrs.get("BUILD_ID"),
            "addr": attrs.get("PROP_ADDR") or "",
            "occ_cls": attrs.get("OCC_CLS") or "",
            "prim_occ": attrs.get("PRIM_OCC") or "",
            "sqfeet": attrs.get("SQFEET") or 0.0,
            "poly_xy": poly_xy,
        })
    return bldgs


def compute_horizon_profile(e, n, z, c, z_ground, z_ant):
    r = np.hypot(e, n)
    az = np.degrees(np.arctan2(e, n)) % 360.0
    dz = z - z_ant
    h_agl = z - z_ground

    # External horizon excludes immediate shed/overhead canopy within SHED_EXCLUDE_FT
    ext = r >= SHED_EXCLUDE_FT
    el_los = np.degrees(np.arctan2(dz, r))
    # Far-field satellite 0.6x First Fresnel Zone clearance
    r_f1 = np.sqrt(LAMBDA_FT * np.maximum(r, 0.1))
    el_f1 = np.degrees(np.arctan2(dz + 0.6 * r_f1, r))

    # Masks: Buildings (Class 6) and All Obstructions (Classes 3,4,5,6 + Class 1 above 8 ft AGL)
    m_bldg = ext & (c == 6)
    m_all = ext & (np.isin(c, [3, 4, 5, 6]) | ((c == 1) & (h_agl > 8.0)))

    # Clean, robust per-degree azimuth horizon profile
    def bin_profile(mask):
        el_out = np.zeros(360)
        f1_out = np.zeros(360)
        dist_out = np.full(360, np.nan)
        h_out = np.full(360, np.nan)
        cnt_out = np.zeros(360, dtype=int)

        az_m = az[mask]
        el_m = el_los[mask]
        f1_m = el_f1[mask]
        r_m = r[mask]
        h_m = h_agl[mask]
        bins = np.floor(az_m).astype(int) % 360

        for a in range(360):
            sel = bins == a
            cnt = int(np.sum(sel))
            cnt_out[a] = cnt
            if cnt == 0:
                continue
            em = el_m[sel]
            fm = f1_m[sel]
            rm = r_m[sel]
            hm = h_m[sel]
            k = -3 if cnt >= 5 else -1
            ip = int(np.argsort(em)[k])
            fp = int(np.argsort(fm)[k])
            el_out[a] = max(0.0, float(em[ip]))
            f1_out[a] = max(0.0, float(fm[fp]))
            dist_out[a] = float(rm[ip])
            h_out[a] = float(hm[ip])
        return el_out, f1_out, dist_out, h_out, cnt_out

    bldg_el, bldg_f1, bldg_dist, bldg_h, bldg_cnt = bin_profile(m_bldg)
    all_el, all_f1, all_dist, all_h, all_cnt = bin_profile(m_all)
    return {
        "az_deg": np.arange(360),
        "bldg_el_deg": bldg_el,
        "bldg_f1_el_deg": bldg_f1,
        "bldg_dist_ft": bldg_dist,
        "bldg_h_agl_ft": bldg_h,
        "bldg_pts": bldg_cnt,
        "all_el_deg": all_el,
        "all_f1_el_deg": all_f1,
        "all_dist_ft": all_dist,
        "all_h_agl_ft": all_h,
        "all_pts": all_cnt,
    }


def join_buildings_with_lidar(bldgs, e, n, z, c, z_ground, z_ant):
    r_all = np.hypot(e, n)
    m_cls6 = (c == 6)
    m_ng = np.isin(c, [1, 4, 5, 6])
    m_gnd = (c == 2)

    results = []
    for b in bldgs:
        poly = b["poly_xy"]
        cx, cy = float(np.mean(poly[:, 0])), float(np.mean(poly[:, 1]))
        c_dist = math.hypot(cx, cy)
        if c_dist > 430.0:
            continue

        # Fast bbox prefilter (+3 ft buffer)
        xmin, ymin = poly.min(axis=0) - 3.0
        xmax, ymax = poly.max(axis=0) + 3.0
        bb_m = (e >= xmin) & (e <= xmax) & (n >= ymin) & (n <= ymax)
        if not np.any(bb_m):
            continue

        path = MplPath(poly)
        pts_bb = np.column_stack([e[bb_m], n[bb_m]])
        inside = path.contains_points(pts_bb, radius=2.0)
        if not np.any(inside):
            continue

        eb = e[bb_m][inside]
        nb = n[bb_m][inside]
        zb = z[bb_m][inside]
        cb = c[bb_m][inside]

        # Local ground around building (within 15 ft of polygon bbox center)
        g_m = m_gnd & (e >= xmin - 12.0) & (e <= xmax + 12.0) & (n >= ymin - 12.0) & (n <= ymax + 12.0)
        zg_loc = float(np.median(z[g_m])) if np.any(g_m) else z_ground

        # Prefer Class 6 building points; fall back to non-ground if Class 6 absent
        sel6 = cb == 6
        src = "Class6"
        if np.sum(sel6) >= 5:
            eu, nu, zu = eb[sel6], nb[sel6], zb[sel6]
        else:
            sel_ng = np.isin(cb, [1, 4, 5, 6]) & ((zb - zg_loc) > 6.0)
            if np.sum(sel_ng) < 3:
                continue
            eu, nu, zu = eb[sel_ng], nb[sel_ng], zb[sel_ng]
            src = "NonGnd*"

        ru = np.hypot(eu, nu)
        azu = np.degrees(np.arctan2(eu, nu)) % 360.0
        h_agl = zu - zg_loc
        roof_med = float(np.median(h_agl))
        roof_peak = float(np.percentile(h_agl, 98))
        # Use 98th percentile roof height for elevation blockage to avoid single chimney noise
        z_peak = zg_loc + roof_peak

        # Elevation angles for each Class 6 point relative to Z_ant
        elu = np.degrees(np.arctan2(zu - z_ant, np.maximum(ru, 1.0)))
        r_f1u = np.sqrt(LAMBDA_FT * np.maximum(ru, 1.0))
        f1u = np.degrees(np.arctan2(zu - z_ant + 0.6 * r_f1u, np.maximum(ru, 1.0)))
        el_max = float(np.percentile(elu, 98)) if len(elu) >= 10 else float(np.max(elu))
        el_f1_max = float(np.percentile(f1u, 98)) if len(f1u) >= 10 else float(np.max(f1u))

        # Circular azimuth span handling wrap-around at 0°/360°
        ang_rad = np.radians(azu)
        az_ctr = math.degrees(math.atan2(np.mean(np.sin(ang_rad)), np.mean(np.cos(ang_rad)))) % 360.0
        d_az = ((azu - az_ctr + 180.0) % 360.0) - 180.0
        az_min = (az_ctr + float(np.min(d_az))) % 360.0
        az_max = (az_ctr + float(np.max(d_az))) % 360.0

        results.append({
            **b,
            "src": src,
            "n_pts": int(len(eu)),
            "min_dist_ft": float(np.min(ru)),
            "ctr_dist_ft": c_dist,
            "az_ctr_deg": az_ctr,
            "az_min_deg": az_min,
            "az_max_deg": az_max,
            "zg_loc_ft": zg_loc,
            "roof_med_ft": roof_med,
            "roof_peak_ft": roof_peak,
            "el_max_deg": max(0.0, el_max),
            "el_f1_max_deg": max(0.0, el_f1_max),
            "cx": cx,
            "cy": cy,
        })

    results.sort(key=lambda d: d["el_max_deg"], reverse=True)
    return results


def load_and_reproject_pass(z_ant_ft: float):
    """Load pass SNR from pass_correlation.csv and recompute Az/El at exact antenna coords."""
    tle = parse_tle(TLE_LINE1, TLE_LINE2)
    sat = SGP4NearEarth(**tle)
    alt_km = z_ant_ft / M2FT / 1000.0

    rows = []
    with open(PASS_CSV) as f:
        r = csv.DictReader(f)
        for row in r:
            dt = datetime.datetime.fromisoformat(row["utc_iso"])
            az, el, rng, _ = sat.az_el_range_doppler(dt, ANT_LAT_DEG, ANT_LON_DEG, alt_km, FREQ_HZ)
            rows.append({
                "sec": int(row["sec"]),
                "az_deg": az,
                "el_deg": el,
                "range_km": rng,
                "snr_db": float(row["snr_inband_db"]),
                "rel_gain_db": float(row["rel_gain_db"]),
            })
    rngs = np.array([x["range_km"] for x in rows])
    tca_idx = int(np.argmin(rngs))
    r_tca = rngs[tca_idx]
    for x in rows:
        fspl = 20.0 * math.log10(x["range_km"] / r_tca)
        x["rel_gain_db"] = x["snr_db"] + fspl
    return {
        "sec": np.array([x["sec"] for x in rows]),
        "az_deg": np.array([x["az_deg"] for x in rows]),
        "el_deg": np.array([x["el_deg"] for x in rows]),
        "snr_db": np.array([x["snr_db"] for x in rows]),
        "rel_gain_db": np.array([x["rel_gain_db"] for x in rows]),
        "tca_idx": tca_idx,
    }


def ground_bounce_models(el_deg: np.ndarray, h_ft: float = ANT_AGL_FT):
    """RHCP turnstile elevation patterns at height h_ft above ground (no reflector)."""
    h_lam = h_ft / LAMBDA_FT
    sin_el = np.sin(np.radians(el_deg))
    cos_el = np.cos(np.radians(el_deg))
    phi = 4.0 * math.pi * h_lam * sin_el
    ejphi = np.exp(-1j * phi)

    # Ideal free-space RHCP turnstile factor
    fs_rhcp = (1.0 + sin_el) / 2.0

    # Ideal PEC ground (horizontal dipole image has opposite phase for both E_phi and E_theta)
    pec_pat = fs_rhcp * np.abs(1.0 - ejphi)

    # Realistic winter soil at 137.9 MHz: eps_r = 13, sigma = 0.005 S/m
    eps0 = 8.854187817e-12
    omega = 2.0 * math.pi * FREQ_HZ
    eps_r, sigma = 13.0, 0.005
    eps_c = eps_r - 1j * sigma / (omega * eps0)
    sq = np.sqrt(eps_c - cos_el**2)
    gamma_h = (sin_el - sq) / (sin_el + sq)
    gamma_v = (eps_c * sin_el - sq) / (eps_c * sin_el + sq)

    # Horizontal turnstile co-pol RHCP total field (note image-theory sign: -gamma_v for E_theta)
    e_tot = 0.5 * ((1.0 + gamma_h * ejphi) + sin_el * (1.0 - gamma_v * ejphi))
    soil_pat = np.abs(e_tot)

    return h_lam, fs_rhcp, pec_pat, soil_pat


def smooth_median(x: np.ndarray, half_win: int = 2) -> np.ndarray:
    out = np.empty_like(x)
    n = len(x)
    for i in range(n):
        out[i] = np.median(x[max(0, i - half_win) : min(n, i + half_win + 1)])
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _fmt_lat_lon(lat_deg: float, lon_deg: float) -> str:
    ns = "N" if lat_deg >= 0 else "S"
    ew = "E" if lon_deg >= 0 else "W"
    return f"{abs(lat_deg):.5f}°{ns}, {abs(lon_deg):.5f}°{ew}"


def make_plot(e, n, z, c, z_ground, bldgs_joined, horizon, sat, immediate_canopy_max_ft,
              site_name=SITE_NAME, ant_lat_deg=ANT_LAT_DEG, ant_lon_deg=ANT_LON_DEG, out_png=OUT_PNG):
    fig = plt.figure(figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor("white")
    h_lam_title = ANT_AGL_FT / LAMBDA_FT
    fig.suptitle(
        f"Site Obstruction & Ground-Bounce Analysis — {_fmt_lat_lon(ant_lat_deg, ant_lon_deg)} ({site_name})\n"
        f"USGS 3DEP LiDAR + FEMA USA Structures  |  Antenna: {ANT_AGL_FT:.0f} ft AGL ({h_lam_title:.2f} λ), No Reflector  |  "
        f"Ground: {z_ground:.1f} ft NAVD88",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel 1: Top-Down Site Map (±280 ft) ---
    ax1 = fig.add_subplot(2, 2, 1)
    map_half = 280.0
    cell = 2.0
    nx = int(2 * map_half / cell)
    m_map = (np.abs(e) <= map_half) & (np.abs(n) <= map_half) & (np.isin(c, [1, 3, 4, 5, 6]))
    h_agl_m = z[m_map] - z_ground
    ix = np.clip(((e[m_map] + map_half) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((n[m_map] + map_half) / cell).astype(int), 0, nx - 1)
    grid = np.full((nx, nx), np.nan)
    # Take max height per 2 ft cell
    np.fmax.at(grid, (iy, ix), h_agl_m)
    grid_plot = np.ma.masked_invalid(np.where(grid > 3.0, grid, np.nan))

    im = ax1.imshow(
        grid_plot, origin="lower", extent=[-map_half, map_half, -map_half, map_half],
        cmap="YlGn", vmin=0.0, vmax=60.0, alpha=0.85, interpolation="nearest",
    )
    cbar1 = fig.colorbar(im, ax=ax1, shrink=0.84, pad=0.02)
    cbar1.set_label("LiDAR Height AGL (ft)", fontsize=8.5)

    # Draw FEMA building polygons
    for b in bldgs_joined:
        if abs(b["cx"]) <= map_half + 40 and abs(b["cy"]) <= map_half + 40:
            patch = MplPolygon(
                b["poly_xy"], closed=True, facecolor="#8d6e63", edgecolor="#212121",
                linewidth=1.1, alpha=0.62, zorder=3,
            )
            ax1.add_patch(patch)
            if b["el_max_deg"] >= 6.0 and b["ctr_dist_ft"] <= 260:
                ax1.text(
                    b["cx"], b["cy"], f"{b['roof_peak_ft']:.0f}ft",
                    fontsize=6.3, fontweight="bold", color="white",
                    ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="#3e2723", edgecolor="none", alpha=0.65),
                )

    # Key pass azimuth rays
    rays = [
        (142.0, "Start 142°", "#1f77b4", "--"),
        (102.0, "Peak 102°", "#00a152", "-"),
        (69.0, "TCA 69°", "#424242", "--"),
        (28.0, "Drop 28°", "#d32f2f", "-."),
        (13.0, "Lost 13°", "#b71c1c", ":"),
    ]
    for raz, rlbl, rcol, rls in rays:
        rr = np.radians(raz)
        ex_r, ny_r = 270.0 * math.sin(rr), 270.0 * math.cos(rr)
        ax1.plot([0, ex_r], [0, ny_r], color=rcol, ls=rls, lw=1.4, zorder=5)
        lx, ly = 235.0 * math.sin(rr), 235.0 * math.cos(rr)
        ax1.text(
            lx, ly, rlbl, fontsize=6.6, fontweight="bold", color=rcol, ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=rcol, alpha=0.88),
        )

    ax1.scatter([0], [0], marker="*", s=180, color="red", edgecolor="black", lw=0.7, zorder=7, label="Antenna (10 ft AGL)")
    ax1.set_xlim(-map_half, map_half)
    ax1.set_ylim(-map_half, map_half)
    ax1.set_aspect("equal")
    ax1.set_xlabel("East from Antenna (ft)")
    ax1.set_ylabel("North from Antenna (ft)")
    ax1.set_title("1. Top-Down Site Map (2022 LiDAR + FEMA Buildings)", fontweight="bold")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    # --- Panel 2: Pass Sector Horizon Profile (Az 0..160°) ---
    ax2 = fig.add_subplot(2, 2, 2)
    az_h = horizon["az_deg"]
    sel = az_h <= 160
    ax2.fill_between(az_h[sel], 0, horizon["all_el_deg"][sel], color="#4caf50", alpha=0.35, label="Trees + Buildings LOS (r > 15 ft)")
    ax2.plot(az_h[sel], horizon["all_el_deg"][sel], color="#2e7d32", lw=1.2)
    ax2.fill_between(az_h[sel], 0, horizon["bldg_el_deg"][sel], color="#795548", alpha=0.65, label="Buildings Only LOS (Class 6, year-round)")
    ax2.plot(az_h[sel], horizon["bldg_el_deg"][sel], color="#3e2723", lw=1.3)
    ax2.plot(az_h[sel], horizon["bldg_f1_el_deg"][sel], color="#3e2723", ls="--", lw=1.1, label="Buildings + 0.6× Fresnel (137.9 MHz)")
    ax2.plot(az_h[sel], horizon["all_f1_el_deg"][sel], color="#1b5e20", ls=":", lw=1.2, label="Trees + Bldg + 0.6× Fresnel")

    # METEOR M2-3 track colored by RelGain_dB
    rel_s = smooth_median(sat["rel_gain_db"], 2)
    pts = np.array([sat["az_deg"], sat["el_deg"]]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    norm = mcolors.Normalize(vmin=0.0, vmax=18.0)
    lc = LineCollection(segs, cmap="viridis", norm=norm, linewidth=4.2, zorder=5)
    lc.set_array(rel_s[:-1])
    ax2.add_collection(lc)
    cbar2 = fig.colorbar(lc, ax=ax2, shrink=0.84, pad=0.02)
    cbar2.set_label("RelGain (dB)", fontsize=8.5)

    # Mark Peak, TCA, Drop, Lost
    peak_idx = int(np.argmax(sat["snr_db"]))
    tca_idx = sat["tca_idx"]
    ax2.scatter(sat["az_deg"][peak_idx], sat["el_deg"][peak_idx], marker="D", s=60, color="#00e676", edgecolor="black", lw=0.7, zorder=6)
    ax2.annotate(f"Peak\nAz {sat['az_deg'][peak_idx]:.0f}°", xy=(sat["az_deg"][peak_idx], sat["el_deg"][peak_idx]),
                 xytext=(108, 43), fontsize=7.2, fontweight="bold", color="#1b5e20", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=0.9))
    ax2.scatter(sat["az_deg"][tca_idx], sat["el_deg"][tca_idx], marker="*", s=130, color="#ff5252", edgecolor="black", lw=0.6, zorder=6)
    ax2.text(sat["az_deg"][tca_idx], sat["el_deg"][tca_idx] + 3.0, "TCA\n40°", fontsize=7.0, ha="center", color="#b71c1c", fontweight="bold")
    ax2.annotate("NNE Collapse\nAz 13°–28°", xy=(22, 27), xytext=(22, 46),
                 fontsize=7.2, fontweight="bold", color="#b71c1c", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=0.9))

    ax2.set_xlim(0, 160)
    ax2.set_ylim(0, 58)
    ax2.set_xlabel("Azimuth (deg, 0°=N, 90°=E, 180°=S)")
    ax2.set_ylabel("Elevation Angle (deg)")
    ax2.set_title("2. Pass Sector Horizon vs METEOR M2-3 Track (r > 15 ft)", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=6.9, framealpha=0.92)

    # --- Panel 3: 360° Polar Skyplot with Measured Obstruction Mask ---
    ax3 = fig.add_subplot(2, 2, 3, projection="polar")
    ax3.set_theta_zero_location("N")
    ax3.set_theta_direction(-1)

    th_h = np.radians(np.append(az_h, 360))
    r_all_h = 90.0 - np.append(horizon["all_el_deg"], horizon["all_el_deg"][0])
    r_bldg_h = 90.0 - np.append(horizon["bldg_el_deg"], horizon["bldg_el_deg"][0])
    ax3.fill_between(th_h, r_all_h, 90.0, color="#4caf50", alpha=0.33, label="Trees + Bldg LOS (r > 15 ft)")
    ax3.plot(th_h, r_all_h, color="#2e7d32", lw=0.9)
    ax3.fill_between(th_h, r_bldg_h, 90.0, color="#795548", alpha=0.62, label="Buildings Only LOS")
    ax3.plot(th_h, r_bldg_h, color="#3e2723", lw=1.0)

    th_s = np.radians(sat["az_deg"])
    r_s = 90.0 - sat["el_deg"]
    pts3 = np.array([th_s, r_s]).T.reshape(-1, 1, 2)
    segs3 = np.concatenate([pts3[:-1], pts3[1:]], axis=1)
    lc3 = LineCollection(segs3, cmap="viridis", norm=norm, linewidth=4.0, zorder=5)
    lc3.set_array(rel_s[:-1])
    ax3.add_collection(lc3)
    ax3.scatter(th_s[peak_idx], r_s[peak_idx], marker="D", s=55, color="#00e676", edgecolor="black", lw=0.7, zorder=6)
    ax3.scatter(th_s[tca_idx], r_s[tca_idx], marker="*", s=130, color="#ff5252", edgecolor="black", lw=0.6, zorder=6)

    ax3.set_ylim(0, 90)
    ax3.set_yticks([0, 30, 60, 90])
    ax3.set_yticklabels(["90°", "60°", "30°", "0°"], fontsize=8)
    ax3.set_rlabel_position(225)
    ax3.grid(True, alpha=0.35)
    ax3.set_title("3. 360° Polar Skyplot with 2022 LiDAR Horizon Mask", fontweight="bold", pad=16)
    ax3.legend(loc="lower left", bbox_to_anchor=(-0.22, -0.11), fontsize=7.3, framealpha=0.92)
    ax3.text(
        0.5, -0.17,
        f"Note: overhead tree canopy directly above shed (r ≤ 15 ft) reaches {immediate_canopy_max_ft:.0f} ft AGL (excluded from horizon mask).",
        transform=ax3.transAxes, fontsize=6.9, ha="center", color="#444444", style="italic",
    )

    # --- Panel 4: Measured Gain vs h=10 ft (1.40 λ) Ground-Bounce Model ---
    ax4 = fig.add_subplot(2, 2, 4)
    asc = np.arange(len(sat["sec"])) <= tca_idx
    desc = np.arange(len(sat["sec"])) >= tca_idx
    el_s = sat["el_deg"]

    # Check Fresnel blockage along track
    az_idx = np.floor(sat["az_deg"]).astype(int) % 360
    bldg_blocked = el_s < horizon["bldg_el_deg"][az_idx]
    bldg_f1_blocked = el_s < horizon["bldg_f1_el_deg"][az_idx]
    veg_blocked = el_s < horizon["all_el_deg"][az_idx]

    ax4.plot(el_s[asc], sat["rel_gain_db"][asc], color="#9ecae1", lw=0.7, alpha=0.5)
    ax4.plot(el_s[asc], rel_s[asc], color="#1f77b4", lw=2.2, label="Measured Asc. (SE→E)")
    ax4.plot(el_s[desc], sat["rel_gain_db"][desc], color="#fcae91", lw=0.7, alpha=0.5)
    ax4.plot(el_s[desc], rel_s[desc], color="#d62728", lw=2.2, label="Measured Desc. (ENE→NNE)")

    # Highlight points where building LOS or Fresnel blocks the satellite
    if np.any(bldg_blocked & desc):
        ax4.scatter(el_s[bldg_blocked & desc], rel_s[bldg_blocked & desc], s=14, color="#3e2723", zorder=5, label="Desc. blocked by Bldg LOS")
    if np.any(veg_blocked & desc):
        ax4.scatter(el_s[veg_blocked & desc], rel_s[veg_blocked & desc] - 0.0, s=10, marker="x", color="#2e7d32", alpha=0.7, zorder=4, label="Desc. behind Tree/Bldg LOS")

    el_grid = np.linspace(1.0, 45.0, 500)
    h_lam, fs_rhcp, pec_pat, soil_pat = ground_bounce_models(el_grid, ANT_AGL_FT)

    # Anchor ground-bounce models to peak of ascending lobe around El=30..36°
    anchor_val = float(np.percentile(rel_s[asc], 95))
    soil_db = 20.0 * np.log10(np.maximum(soil_pat, 1e-4))
    soil_db = soil_db - np.max(soil_db[(el_grid >= 25) & (el_grid <= 40)]) + anchor_val
    pec_db = 20.0 * np.log10(np.maximum(pec_pat, 1e-4))
    pec_db = np.clip(pec_db - np.max(pec_db[(el_grid >= 25) & (el_grid <= 40)]) + anchor_val, -10.0, 22.0)

    ax4.plot(el_grid, soil_db, color="#ff7f0e", lw=2.0, ls="-", label=f"No-refl. winter soil (h={ANT_AGL_FT:.0f}ft = {h_lam:.2f}λ)")
    ax4.plot(el_grid, pec_db, color="#7f7f7f", lw=1.2, ls="--", label="No-refl. ideal PEC ground")

    # Mark theoretical PEC lobes & nulls
    ax4.axvline(10.3, color="#999999", ls=":", lw=0.9)
    ax4.axvline(20.9, color="#999999", ls=":", lw=0.9)
    ax4.axvline(32.3, color="#999999", ls=":", lw=0.9)
    ax4.text(10.3, 20.6, "Lobe\n10.3°", fontsize=6.5, ha="center", color="#555555")
    ax4.text(20.9, 20.6, "Null\n20.9°", fontsize=6.5, ha="center", color="#555555")
    ax4.text(32.3, 20.6, "Lobe\n32.3°", fontsize=6.5, ha="center", color="#555555")

    ax4.set_xlim(0, 42.5)
    ax4.set_ylim(-5, 22.8)
    ax4.set_xlabel("Elevation Angle (deg)")
    ax4.set_ylabel("Relative Gain Proxy: SNR + FSPL_rel (dB)")
    ax4.set_title(f"4. Gain vs Elevation: h = {ANT_AGL_FT:.0f} ft ({h_lam:.2f}λ) No-Reflector Model", fontweight="bold")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="lower right", fontsize=6.9, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global EPT_DIR, FEMA_JSON, PASS_CSV, OUT_CSV, OUT_PNG
    global SITE_NAME, ANT_LAT_DEG, ANT_LON_DEG, ANT_AGL_FT, FREQ_HZ, LAMBDA_M, LAMBDA_FT, SHED_EXCLUDE_FT

    ap = argparse.ArgumentParser(description="Analyze LiDAR/FEMA site obstructions around an antenna.")
    ap.add_argument("--config", default=None, help="Path to site_config.json")
    ap.add_argument("--ept-dir", default=None, help="Directory containing USGS EPT .laz nodes")
    ap.add_argument("--fema-json", default=None, help="Path to FEMA structures JSON export")
    ap.add_argument("--pass-csv", default=None, help="Path to pass_correlation.csv")
    ap.add_argument("--lat", type=float, default=None, help="Antenna latitude (deg)")
    ap.add_argument("--lon", type=float, default=None, help="Antenna longitude (deg)")
    ap.add_argument("--ant-agl", type=float, default=None, help="Antenna height AGL (ft)")
    ap.add_argument("--freq-mhz", type=float, default=None, help="RF frequency (MHz)")
    ap.add_argument("--site-name", default=None, help="Display name for site")
    ap.add_argument("--out-csv", default=OUT_CSV, help="Output horizon CSV path")
    ap.add_argument("--out-png", default=OUT_PNG, help="Output PNG plot path")
    args = ap.parse_args()

    cfg = {}
    if args.config and os.path.isfile(args.config):
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)

    EPT_DIR = args.ept_dir or cfg.get("ept_dir", EPT_DIR)
    FEMA_JSON = args.fema_json or cfg.get("fema_json", FEMA_JSON)
    PASS_CSV = args.pass_csv or PASS_CSV
    OUT_CSV = args.out_csv
    OUT_PNG = args.out_png
    SITE_NAME = args.site_name or cfg.get("site_name", SITE_NAME)
    ANT_LAT_DEG = args.lat if args.lat is not None else float(cfg.get("lat_deg", ANT_LAT_DEG))
    ANT_LON_DEG = args.lon if args.lon is not None else float(cfg.get("lon_deg", ANT_LON_DEG))
    ANT_AGL_FT = args.ant_agl if args.ant_agl is not None else float(cfg.get("ant_agl_ft", ANT_AGL_FT))
    if args.freq_mhz is not None:
        FREQ_HZ = args.freq_mhz * 1e6
    elif "freq_hz" in cfg:
        FREQ_HZ = float(cfg["freq_hz"])
    SHED_EXCLUDE_FT = float(cfg.get("shed_exclude_ft", SHED_EXCLUDE_FT))
    LAMBDA_M = C_MPS / FREQ_HZ
    LAMBDA_FT = LAMBDA_M * M2FT

    e, n, z, c, n_nodes = load_lidar_points(EPT_DIR, ANT_LAT_DEG, ANT_LON_DEG)
    r = np.hypot(e, n)
    print(f"Loaded {len(e):,} valid LiDAR pts (r <= {MAX_RADIUS_FT:.0f} ft) from {n_nodes} EPT nodes")

    z_ground = float(np.median(z[(c == 2) & (r <= 30.0)]))
    z_ant = z_ground + ANT_AGL_FT
    print(f"Ground elevation (r<=30 ft): {z_ground:.2f} ft NAVD88 ({z_ground/M2FT:.2f} m)")
    print(f"Antenna elevation (10 ft AGL): {z_ant:.2f} ft NAVD88 ({z_ant/M2FT:.2f} m)")

    # Immediate overhead canopy / shed check (r <= 15 ft)
    imm_veg = (r <= SHED_EXCLUDE_FT) & np.isin(c, [1, 4, 5]) & ((z - z_ground) > 10.0)
    imm_max = float(np.percentile(z[imm_veg] - z_ground, 98)) if np.any(imm_veg) else 0.0
    print(f"Immediate overhead vegetation/structure (r<=15 ft, H>10 ft): {np.sum(imm_veg)} pts, p98 height={imm_max:.1f} ft AGL")
    imm_c6 = (r <= SHED_EXCLUDE_FT) & (c == 6)
    print(f"Class 6 (Building) pts within r<=15 ft: {np.sum(imm_c6)}")

    horizon = compute_horizon_profile(e, n, z, c, z_ground, z_ant)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "az_deg", "bldg_el_deg", "bldg_f1_el_deg", "bldg_dist_ft", "bldg_h_agl_ft", "bldg_pts",
            "all_el_deg", "all_f1_el_deg", "all_dist_ft", "all_h_agl_ft", "all_pts",
        ])
        for a in range(360):
            w.writerow([
                a,
                f"{horizon['bldg_el_deg'][a]:.2f}",
                f"{horizon['bldg_f1_el_deg'][a]:.2f}",
                "" if np.isnan(horizon["bldg_dist_ft"][a]) else f"{horizon['bldg_dist_ft'][a]:.1f}",
                "" if np.isnan(horizon["bldg_h_agl_ft"][a]) else f"{horizon['bldg_h_agl_ft'][a]:.1f}",
                int(horizon["bldg_pts"][a]),
                f"{horizon['all_el_deg'][a]:.2f}",
                f"{horizon['all_f1_el_deg'][a]:.2f}",
                "" if np.isnan(horizon["all_dist_ft"][a]) else f"{horizon['all_dist_ft'][a]:.1f}",
                "" if np.isnan(horizon["all_h_agl_ft"][a]) else f"{horizon['all_h_agl_ft'][a]:.1f}",
                int(horizon["all_pts"][a]),
            ])

    bldgs = load_fema_buildings(FEMA_JSON, ANT_LAT_DEG, ANT_LON_DEG)
    bldgs_joined = join_buildings_with_lidar(bldgs, e, n, z, c, z_ground, z_ant)
    print(f"\nJoined {len(bldgs_joined)} / {len(bldgs)} FEMA structures (r<=430 ft) with 2022 LiDAR heights")
    print("\n=== Ranked Nearby Buildings (LOS El > 3° from 10 ft AGL) ===")
    print("  Addr / ID                  | Src     | MinDist | RoofMed/Pk | Az Span        | LOS El | 0.6×F1 El")
    for b in bldgs_joined:
        if b["el_max_deg"] < 3.0:
            continue
        lbl = (b["addr"] or f"BUILD_{b['build_id']}")[:26]
        print(
            f"  {lbl:26s} | {b['src']:7s} | {b['min_dist_ft']:5.1f} ft | "
            f"{b['roof_med_ft']:4.1f}/{b['roof_peak_ft']:4.1f} ft | "
            f"{b['az_min_deg']:5.1f}°-{b['az_max_deg']:5.1f}° | "
            f"{b['el_max_deg']:5.1f}° | {b['el_f1_max_deg']:5.1f}°"
        )

    # Check buildings specifically inside pass sector (0°..150°)
    print("\n=== Buildings Affecting METEOR M2-3 Azimuth Sector (0°-150°) ===")
    for b in bldgs_joined:
        if b["el_max_deg"] >= 2.0 and (b["az_ctr_deg"] <= 155.0 or b["az_ctr_deg"] >= 350.0):
            lbl = (b["addr"] or f"BUILD_{b['build_id']}")[:26]
            print(
                f"  Az_ctr={b['az_ctr_deg']:5.1f}° ({b['az_min_deg']:5.1f}°-{b['az_max_deg']:5.1f}°) | "
                f"{lbl:26s} | dist={b['min_dist_ft']:5.1f} ft | peak={b['roof_peak_ft']:4.1f} ft | "
                f"LOS={b['el_max_deg']:4.1f}° | F1={b['el_f1_max_deg']:4.1f}°"
            )

    sat = load_and_reproject_pass(z_ant)
    print("\n=== Pass Trajectory vs Horizon Clearance (30 s steps + collapse zone) ===")
    print("  t(s) |   Az   |   El   | RelGain | BldgLOS | BldgF1 | AllLOS  | AllF1   | Status")
    check_ts = list(range(0, 500, 30)) + [500, 510, 520, 530, 540, 550, 560, 570, 585]
    for ts in check_ts:
        if ts >= len(sat["sec"]):
            continue
        ai = int(math.floor(sat["az_deg"][ts])) % 360
        el_v = sat["el_deg"][ts]
        bl, bf = horizon["bldg_el_deg"][ai], horizon["bldg_f1_el_deg"][ai]
        al, af = horizon["all_el_deg"][ai], horizon["all_f1_el_deg"][ai]
        flags = []
        if el_v < bl:
            flags.append("BLDG_LOS")
        elif el_v < bf:
            flags.append("bldg_F1")
        if el_v < al:
            flags.append("VEG_LOS")
        elif el_v < af:
            flags.append("veg_F1")
        st = ",".join(flags) if flags else "clear"
        print(
            f"  {ts:4d} | {sat['az_deg'][ts]:5.1f}° | {el_v:5.1f}° | {sat['rel_gain_db'][ts]:+6.2f}  | "
            f"{bl:6.1f}° | {bf:5.1f}° | {al:6.1f}° | {af:6.1f}° | {st}"
        )

    # Print exact h=10 ft ground-bounce summary
    el_g = np.linspace(1.0, 50.0, 491)
    h_lam, _, pec_p, soil_p = ground_bounce_models(el_g, ANT_AGL_FT)
    print(f"\n=== No-Reflector Ground-Bounce Model (h = {ANT_AGL_FT:.1f} ft = {h_lam:.3f} λ @ 137.9 MHz) ===")
    for k in [0.5, 1.0, 1.5, 2.0]:
        s = k / (2.0 * h_lam)
        if s <= 1.0:
            ang = math.degrees(math.asin(s))
            kind = "LOBE" if k in (0.5, 1.5) else "NULL"
            print(f"  PEC {kind} (n={k}): El = {ang:.1f}°")
    # Soil model local extrema
    soil_db = 20.0 * np.log10(np.maximum(soil_p, 1e-4))
    for i in range(1, len(el_g) - 1):
        if soil_db[i] > soil_db[i - 1] and soil_db[i] > soil_db[i + 1]:
            print(f"  Soil LOBE: El = {el_g[i]:.1f}° (rel {soil_db[i]:.2f} dB)")
        elif soil_db[i] < soil_db[i - 1] and soil_db[i] < soil_db[i + 1]:
            print(f"  Soil NULL: El = {el_g[i]:.1f}° (rel {soil_db[i]:.2f} dB)")

    make_plot(e, n, z, c, z_ground, bldgs_joined, horizon, sat, imm_max,
              site_name=SITE_NAME, ant_lat_deg=ANT_LAT_DEG, ant_lon_deg=ANT_LON_DEG, out_png=OUT_PNG)
    print(f"\nSaved CSV : {OUT_CSV}")
    print(f"Saved PNG : {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
