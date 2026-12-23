#!/usr/bin/env python3
"""Local HTTP server for SatPass RF Lab.

Serves the offline Three.js web interface from viewer/ and REST APIs for:
  - GET    /api/sites
  - POST   /api/sites
  - DELETE /api/sites/<site_id>
  - GET    /api/site?site=<site_id>
  - PATCH  /api/site?site=<site_id>
  - GET    /api/site/horizon?site=<site_id>&format=csv|mask&layer=all|bldg
  - GET    /api/passes?site=<site_id>
  - GET    /api/pass/<pass_id>?site=<site_id>
  - PATCH  /api/pass/<pass_id>?site=<site_id>
  - DELETE /api/pass/<pass_id>?site=<site_id>
  - GET    /api/settings
  - PATCH  /api/settings
  - GET    /api/ziq_files  (alias: /api/recordings)
  - GET    /api/tle?sat=<key>
  - POST   /api/predict
  - POST   /api/analyze
"""

import argparse
import base64
import datetime
import http.server
import json
import math
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
VIEWER_DIR = os.path.join(ROOT_DIR, "viewer")
SITES_DIR = os.path.join(ROOT_DIR, "sites")
DEFAULT_SITE_ID = "demo_suburban"
SITE_JSON = os.path.join(SITES_DIR, DEFAULT_SITE_ID, "site_3d.json")
PASSES_DIR = os.path.join(SITES_DIR, DEFAULT_SITE_ID, "passes")
SETTINGS_JSON = os.path.join(ROOT_DIR, "studio_settings.json")
RECORDING_EXTS = (".ziq", ".wav")
VALID_ANTENNA_TYPES = {"turnstile", "v_dipole_120", "qfh", "h_dipole", "v_dipole"}
VALID_GROUND_TYPES = {"average_soil", "dry_soil", "wet_soil", "pec", "free_space"}
VALID_SIGNAL_MODES = {"meteor_lrpt", "noaa_apt", "generic_nb"}

sys.path.insert(0, ROOT_DIR)

# Ensure proper ES module MIME type on all Python/macOS installs
mimetypes.add_type("application/javascript; charset=utf-8", ".js")
mimetypes.add_type("application/javascript; charset=utf-8", ".mjs")
mimetypes.add_type("text/css; charset=utf-8", ".css")
mimetypes.add_type("application/json; charset=utf-8", ".json")

PASS_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
PASS_COLORS = ["#38bdf8", "#f472b6", "#a78bfa", "#34d399", "#fbbf24", "#fb923c"]

SAT_CATALOG = {
    "METEOR-M2-3": {"catnr": 57166, "name": "METEOR M2-3", "freq_mhz": 137.900},
    "METEOR-M2-4": {"catnr": 59051, "name": "METEOR M2-4", "freq_mhz": 137.900},
    "NOAA-15":     {"catnr": 25338, "name": "NOAA 15",     "freq_mhz": 137.620},
    "NOAA-18":     {"catnr": 28654, "name": "NOAA 18",     "freq_mhz": 137.9125},
    "NOAA-19":     {"catnr": 33591, "name": "NOAA 19",     "freq_mhz": 137.100},
}

FALLBACK_M23_TLE = (
    "METEOR M2-3\n"
    "1 57166U 23091A   26354.64403669 -.00000021  00000-0  94129-5 0  9992\n"
    "2 57166  98.5847  45.5593 0003806   4.9774 355.1442 14.24058771181055"
)

ANALYZE_LOCK = threading.Lock()


def default_studio_config():
    extra_sites = {}
    local_dir = os.path.join(ROOT_DIR, "local")
    local_site = os.path.join(local_dir, "site_3d.json")
    if os.path.isfile(local_site):
        extra_sites["local"] = {
            "site_json": local_site,
            "passes_dir": os.path.join(local_dir, "passes"),
            "protected": True,
        }
    return {
        "sites_dir": SITES_DIR,
        "default_site_id": DEFAULT_SITE_ID,
        "ziq_dirs": [ROOT_DIR],
        "settings_json": SETTINGS_JSON,
        "extra_sites": extra_sites,
    }


def load_settings(cfg: dict) -> dict:
    """Load persisted local settings (e.g., extra recording_dirs)."""
    path = cfg.get("settings_json", SETTINGS_JSON)
    raw = {}
    if path and os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f) or {}
        except Exception as exc:
            sys.stderr.write(f"[satpass] could not read settings {path}: {exc}\n")
    dirs = []
    seen = set()
    for d in raw.get("recording_dirs") or []:
        if not isinstance(d, str):
            continue
        expanded = os.path.abspath(os.path.expanduser(d.strip()))
        if not expanded or not os.path.isdir(expanded):
            continue
        rp = os.path.realpath(expanded)
        if rp in seen:
            continue
        seen.add(rp)
        dirs.append(expanded)
    return {"recording_dirs": dirs}


def save_settings(cfg: dict, patch: dict) -> dict:
    """Validate and save local studio settings without copying recordings."""
    path = cfg.get("settings_json", SETTINGS_JSON)
    current = load_settings(cfg)
    if "recording_dirs" in patch:
        raw_dirs = patch["recording_dirs"]
        if not isinstance(raw_dirs, list):
            raise ValueError("recording_dirs must be a list of directory paths.")
        clean_dirs = []
        seen = set()
        for item in raw_dirs:
            if not isinstance(item, str):
                raise ValueError("Each recording directory must be a string.")
            s = item.strip()
            if not s:
                continue
            expanded = os.path.abspath(os.path.expanduser(s))
            if not os.path.isdir(expanded):
                raise ValueError(f"Directory not found: {s}")
            rp = os.path.realpath(expanded)
            if rp in seen:
                continue
            seen.add(rp)
            clean_dirs.append(expanded)
        current["recording_dirs"] = clean_dirs

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)
    return current


def _effective_recording_dirs(cfg: dict) -> list:
    out = []
    seen = set()
    for d in list(cfg.get("ziq_dirs") or [ROOT_DIR]) + load_settings(cfg)["recording_dirs"]:
        if not d:
            continue
        ad = os.path.abspath(d)
        rp = os.path.realpath(ad)
        if rp in seen:
            continue
        seen.add(rp)
        out.append(ad)
    return out


def _count_passes(passes_dir: str) -> int:
    if not os.path.isdir(passes_dir):
        return 0
    return sum(1 for fn in os.listdir(passes_dir) if fn.endswith(".json"))


def _site_summary(site_id: str, site_json: str, passes_dir: str, protected: bool) -> dict:
    with open(site_json, encoding="utf-8") as f:
        data = json.load(f)
    meta = data.get("site") or {}
    return {
        "id": site_id,
        "name": meta.get("name", site_id),
        "lat": meta.get("lat", 0.0),
        "lon": meta.get("lon", 0.0),
        "z_ground_ft": meta.get("z_ground_ft", 0.0),
        "default_ant_agl_ft": meta.get("default_ant_agl_ft", 10.0),
        "freq_hz": meta.get("freq_hz", 137.9e6),
        "source": meta.get("source", "usgs_lidar"),
        "building_count": len(data.get("buildings") or []),
        "tree_count": (len(data.get("trees_ext") or []) + len(data.get("trees_overhead") or [])) // 3,
        "pass_count": _count_passes(passes_dir),
        "protected": bool(protected),
    }


def list_sites(cfg: dict) -> dict:
    sites_dir = cfg.get("sites_dir", SITES_DIR)
    extra = cfg.get("extra_sites") or {}
    default_id = cfg.get("default_site_id", DEFAULT_SITE_ID)
    items = []
    seen = set()

    # Include extra sites (e.g., local / custom)
    for sid, info in extra.items():
        sjson = info.get("site_json", "")
        if not os.path.isfile(sjson):
            continue
        try:
            items.append(_site_summary(sid, sjson, info.get("passes_dir", ""), info.get("protected", True)))
            seen.add(sid)
        except Exception as exc:
            sys.stderr.write(f"[satpass] skipping site {sid}: {exc}\n")

    # Include directory-based sites in sites/
    if os.path.isdir(sites_dir):
        for sid in sorted(os.listdir(sites_dir)):
            if sid in seen or not PASS_ID_RE.match(sid):
                continue
            sdir = os.path.join(sites_dir, sid)
            sjson = os.path.join(sdir, "site_3d.json")
            if not (os.path.isdir(sdir) and os.path.isfile(sjson)):
                continue
            try:
                items.append(_site_summary(sid, sjson, os.path.join(sdir, "passes"), sid == DEFAULT_SITE_ID))
                seen.add(sid)
            except Exception as exc:
                sys.stderr.write(f"[satpass] skipping site {sid}: {exc}\n")

    if default_id not in seen and items:
        default_id = items[0]["id"]
    return {"default_site_id": default_id, "sites": items}


def resolve_site_paths(cfg: dict, site_id: str = None):
    # Legacy single-site config fallback (if tests pass site_json/passes_dir directly)
    if "site_json" in cfg and "sites_dir" not in cfg:
        return (site_id or DEFAULT_SITE_ID, cfg["site_json"], cfg["passes_dir"], True)

    sid = (site_id or "").strip() or cfg.get("default_site_id", DEFAULT_SITE_ID)
    if not PASS_ID_RE.match(sid):
        raise ValueError("Invalid site id")

    extra = cfg.get("extra_sites") or {}
    if sid in extra:
        info = extra[sid]
        return (sid, info["site_json"], info["passes_dir"], bool(info.get("protected", True)))

    sites_dir = cfg.get("sites_dir", SITES_DIR)
    sdir = os.path.join(sites_dir, sid)
    real_root = os.path.realpath(sites_dir)
    real_sdir = os.path.realpath(sdir)
    if os.path.commonpath([real_sdir, real_root]) != real_root:
        raise ValueError("Invalid site id")
    return (sid, os.path.join(sdir, "site_3d.json"), os.path.join(sdir, "passes"), sid == DEFAULT_SITE_ID)


def create_site(cfg: dict, req: dict) -> dict:
    import build_viewer_data as bvd
    import fetch_site_data as fsd

    name = (req.get("name") or "").strip()[:80]
    if not name:
        raise ValueError("Site name is required.")
    lat = float(req.get("lat"))
    lon = float(req.get("lon"))
    if not (-90.0 <= lat <= 90.0):
        raise ValueError("Latitude must be between -90 and 90.")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError("Longitude must be between -180 and 180.")
    ant_agl_ft = max(1.0, min(150.0, float(req.get("ant_agl_ft") or 10.0)))
    ground_elev_ft = float(req.get("ground_elev_ft") or 0.0)
    freq_mhz = max(1.0, min(30000.0, float(req.get("freq_mhz") or 137.9)))
    freq_hz = freq_mhz * 1e6
    source = (req.get("source") or "osm").strip().lower()
    anonymize = bool(req.get("anonymize", False))

    if source not in ("osm", "flat", "usgs_lidar"):
        raise ValueError(f"Unsupported site source: {source}")

    sites_dir = cfg.get("sites_dir", SITES_DIR)
    os.makedirs(sites_dir, exist_ok=True)
    base_slug = sanitize_pass_id(name.lower()).lower()[:48] or "site"
    site_id = base_slug
    extra = cfg.get("extra_sites") or {}
    k = 2
    while os.path.exists(os.path.join(sites_dir, site_id)) or site_id in extra:
        site_id = f"{base_slug}_{k}"
        k += 1

    sdir = os.path.join(sites_dir, site_id)
    os.makedirs(os.path.join(sdir, "passes"), exist_ok=True)
    site_json = os.path.join(sdir, "site_3d.json")
    passes_dir = os.path.join(sdir, "passes")

    try:
        if source == "flat":
            bvd.build_flat_site(
                out_site_json=site_json,
                site_name=name,
                lat_deg=lat,
                lon_deg=lon,
                ground_elev_ft=ground_elev_ft,
                ant_agl_ft=ant_agl_ft,
                freq_hz=freq_hz,
            )
        elif source == "osm":
            fsd.fetch_osm_site(
                lat_deg=lat,
                lon_deg=lon,
                out_site_json=site_json,
                site_name=name,
                ant_agl_ft=ant_agl_ft,
                ground_elev_ft=ground_elev_ft,
                freq_hz=freq_hz,
                anonymize=anonymize,
            )
        elif source == "usgs_lidar":
            try:
                import laspy  # noqa: F401
            except ImportError as exc:
                raise ValueError(
                    "USGS LiDAR requires optional package laspy[lazrs]. "
                    "Install it with: pip install \"laspy[lazrs]\" — or choose OpenStreetMap 3D or Flat Ground."
                ) from exc
            with tempfile.TemporaryDirectory(prefix="satpass_lidar_") as tmp:
                fema_json = os.path.join(tmp, "fema_structures.json")
                fsd.fetch_fema_buildings(lat, lon, 450.0, fema_json)
                matches = fsd.find_ept_datasets(lat, lon)
                if not matches:
                    raise ValueError(f"No USGS 3DEP EPT dataset found covering ({lat:.4f}, {lon:.4f}). Try OpenStreetMap 3D.")
                ept_dir = os.path.join(tmp, "ept_nodes")
                fsd.fetch_ept_nodes(matches[0][0], lat, lon, 420.0, ept_dir, max_nodes=80)
                bvd.build_site(
                    ept_dir=ept_dir,
                    fema_json=fema_json,
                    out_site_json=site_json,
                    site_name=name,
                    ant_lat_deg=lat,
                    ant_lon_deg=lon,
                    ant_agl_ft=ant_agl_ft,
                    freq_hz=freq_hz,
                    anonymize=anonymize,
                    max_tree_pts=22000,
                )
    except Exception:
        shutil.rmtree(sdir, ignore_errors=True)
        raise

    return {"ok": True, "site": _site_summary(site_id, site_json, passes_dir, False)}


def delete_site(cfg: dict, site_id: str) -> dict:
    sid, _sjson, _pdir, protected = resolve_site_paths(cfg, site_id)
    if protected:
        raise ValueError(f"Site '{sid}' is protected and cannot be deleted.")
    sites_dir = cfg.get("sites_dir", SITES_DIR)
    sdir = os.path.join(sites_dir, sid)
    if not os.path.isdir(sdir):
        raise FileNotFoundError(f"Site '{sid}' not found.")
    shutil.rmtree(sdir)
    return {"ok": True, "deleted": sid}


def _resolve_recording_path(rec_input: str, rec_dirs) -> str:
    rec_input = (rec_input or "").strip()
    if not rec_input:
        raise ValueError("Missing ziq_file.")
    if not rec_input.lower().endswith(RECORDING_EXTS):
        raise ValueError("Only .ziq and .wav recording files are allowed.")

    allowed_roots = [os.path.realpath(d) for d in rec_dirs]
    candidates = [rec_input] if os.path.isabs(rec_input) else [os.path.join(d, rec_input) for d in rec_dirs]

    for cand in candidates:
        real_cand = os.path.realpath(cand)
        if any(os.path.commonpath([real_cand, root]) == root for root in allowed_roots):
            if os.path.isfile(real_cand):
                return real_cand
            raise ValueError(f"File not found: {rec_input}")

    raise ValueError("Recording file must be located inside a configured recording directory.")


_resolve_ziq_path = _resolve_recording_path


def update_site_config(cfg: dict, site_id: str, body: dict) -> dict:
    """Persist per-site antenna profile and default AGL height into site_3d.json."""
    _sid, site_json, _pdir, _prot = resolve_site_paths(cfg, site_id)
    if not os.path.isfile(site_json):
        raise FileNotFoundError(f"Site file not found: {site_json}")

    with open(site_json, encoding="utf-8") as f:
        data = json.load(f)
    meta = data.setdefault("site", {})

    if "antenna" in body:
        ant = body["antenna"]
        if not isinstance(ant, dict):
            raise ValueError("antenna must be an object.")
        ant_type = str(ant.get("antennaType") or "turnstile").strip()
        if ant_type not in VALID_ANTENNA_TYPES:
            raise ValueError(f"Unsupported antennaType: {ant_type}")
        height_ft = max(1.0, min(150.0, float(ant.get("heightFt", meta.get("default_ant_agl_ft", 10.0)))))
        reflector = "quarter_wave" if ant.get("reflector") == "quarter_wave" else "none"
        ground_type = str(ant.get("groundType") or "average_soil").strip()
        if ground_type == "winter_soil":
            ground_type = "average_soil"
        if ground_type not in VALID_GROUND_TYPES:
            raise ValueError(f"Unsupported groundType: {ground_type}")
        phase_deg = max(-180.0, min(180.0, float(ant.get("phaseDeg", 90.0))))
        amp_balance = max(0.0, min(1.0, float(ant.get("ampBalance", 1.0))))
        az_rot_deg = float(ant.get("azRotDeg", 0.0)) % 360.0

        meta["antenna"] = {
            "antennaType": ant_type,
            "heightFt": round(height_ft, 2),
            "reflector": reflector,
            "groundType": ground_type,
            "phaseDeg": round(phase_deg, 1),
            "ampBalance": round(amp_balance, 3),
            "azRotDeg": round(az_rot_deg, 1),
        }
        meta["default_ant_agl_ft"] = round(height_ft, 2)
    elif "default_ant_agl_ft" in body:
        meta["default_ant_agl_ft"] = round(max(1.0, min(150.0, float(body["default_ant_agl_ft"]))), 2)

    with open(site_json, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    return {"ok": True, "site": meta}


def export_site_horizon(cfg: dict, site_id: str, fmt: str = "csv", layer: str = "all"):
    """Export 360° horizon obstruction mask as CSV or Gpredict/SatDump az el txt."""
    sid, site_json, _pdir, _prot = resolve_site_paths(cfg, site_id)
    data = _load_site_json(site_json)
    meta = data.get("site") or {}
    hz = data.get("horizon") or {}

    az_list = hz.get("az_deg") or list(range(360))
    bldg_el = hz.get("bldg_el") or [0.0] * len(az_list)
    bldg_f1 = hz.get("bldg_f1") or [0.0] * len(az_list)
    all_el = hz.get("all_el") or [0.0] * len(az_list)
    all_f1 = hz.get("all_f1") or [0.0] * len(az_list)

    fmt_clean = (fmt or "csv").strip().lower()
    layer_clean = "bldg" if (layer or "all").strip().lower() == "bldg" else "all"

    if fmt_clean == "mask":
        vals = bldg_el if layer_clean == "bldg" else all_el
        lines = [
            f"# Horizon mask exported by SatPass RF Lab",
            f"# Site: {meta.get('name', sid)} ({meta.get('lat', 0.0)}, {meta.get('lon', 0.0)})",
            f"# Layer: {'buildings_only' if layer_clean == 'bldg' else 'buildings_and_trees'}",
            f"# Format: az_deg el_deg",
        ]
        for i in range(min(360, len(az_list))):
            lines.append(f"{int(round(float(az_list[i])))} {float(vals[i]):.1f}")
        content = "\n".join(lines) + "\n"
        return "text/plain; charset=utf-8", content.encode("utf-8"), f"{sid}_horizon_mask.txt"

    if fmt_clean != "csv":
        raise ValueError(f"Unsupported export format: {fmt_clean!r} (expected 'csv' or 'mask').")

    lines = ["az_deg,bldg_el_deg,bldg_f1_deg,all_el_deg,all_f1_deg"]
    for i in range(min(360, len(az_list))):
        lines.append(
            f"{int(round(float(az_list[i])))},{float(bldg_el[i]):.2f},{float(bldg_f1[i]):.2f},"
            f"{float(all_el[i]):.2f},{float(all_f1[i]):.2f}"
        )
    content = "\n".join(lines) + "\n"
    return "text/csv; charset=utf-8", content.encode("utf-8"), f"{sid}_horizon.csv"


def _load_site_json(site_json: str) -> dict:
    if not os.path.isfile(site_json):
        raise ValueError(
            f"Site file not found: {site_json}. "
            "Run 'python3 build_viewer_data.py --demo' or 'python3 build_viewer_data.py --flat-site ...' first."
        )
    with open(site_json, encoding="utf-8") as f:
        return json.load(f)


def sanitize_pass_id(pid: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", pid.strip()).strip("_.-")
    return slug[:80] or "pass"


def parse_filename_utc(filename: str) -> datetime.datetime:
    """Parse UTC recording timestamp from SatDump, SDR++, SDR#, or GQRX filenames."""
    import analyze_pass as atp
    return atp.parse_filename_utc(filename)


def build_waterfall_b64(freqs, psds, n_est, n_bins=96, f_min_hz=-120000.0, f_max_hz=120000.0, db_min=-4.0, db_max=22.0):
    """Bin 1s PSDs across [f_min_hz, f_max_hz] into n_bins uint8 dB above noise floor."""
    import numpy as np

    n_sec = len(psds)
    edges = np.linspace(f_min_hz, f_max_hz, n_bins + 1)
    wf_db = np.empty((n_sec, n_bins), dtype=np.float32)

    for b in range(n_bins):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(m):
            wf_db[:, b] = db_min
            continue
        band = np.mean(psds[:, m], axis=1)
        wf_db[:, b] = 10.0 * np.log10(np.maximum(band / np.maximum(n_est, 1e-12), 1e-4))

    scaled = (wf_db - db_min) / (db_max - db_min) * 255.0
    u8 = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
    return {
        "n_bins": int(n_bins),
        "n_sec": int(n_sec),
        "f_min_khz": round(f_min_hz / 1000.0, 1),
        "f_max_khz": round(f_max_hz / 1000.0, 1),
        "db_min": float(db_min),
        "db_max": float(db_max),
        "data_b64": base64.b64encode(u8.tobytes()).decode("ascii"),
    }


def parse_tle_block(tle_text: str):
    lines = [ln.strip() for ln in (tle_text or "").splitlines() if ln.strip()]
    if len(lines) >= 3 and lines[1].startswith("1 ") and lines[2].startswith("2 "):
        return lines[0], lines[1], lines[2]
    if len(lines) >= 2 and lines[0].startswith("1 ") and lines[1].startswith("2 "):
        return f"NORAD {lines[0][2:7].strip()}", lines[0], lines[1]
    raise ValueError("TLE must contain two lines starting with '1 ' and '2 ' (optional name line above).")


def pass_summary(p: dict) -> dict:
    return {
        "id": p["id"],
        "label": p.get("label", p["id"]),
        "sat_name": p.get("sat_name", ""),
        "ziq_file": p.get("ziq_file", ""),
        "tag": p.get("tag", ""),
        "notes": p.get("notes", ""),
        "has_waterfall": bool(p.get("waterfall", {}).get("data_b64")),
        "utc_start": p.get("utc_start", ""),
        "utc_end": p.get("utc_end", ""),
        "duration_s": p.get("duration_s", 0),
        "mode": p.get("mode", "meteor_lrpt"),
        "doppler_locked": p.get("doppler_locked", True),
        "doppler_rms_hz": p.get("doppler_rms_hz"),
        "lo_offset_hz": p.get("lo_offset_hz"),
        "max_el_deg": p.get("max_el_deg"),
        "peak_snr_db": p.get("peak_snr_db"),
        "peak_rel_gain_db": p.get("peak_rel_gain_db"),
        "peak_az_deg": p.get("peak_az_deg"),
        "peak_el_deg": p.get("peak_el_deg"),
        "tca_sec": p.get("tca_sec"),
        "peak_sec": p.get("peak_sec"),
        "color": p.get("color", "#38bdf8"),
    }


def fetch_tle_for_sat(sat_key: str) -> dict:
    key = (sat_key or "METEOR-M2-3").upper()
    info = SAT_CATALOG.get(key)
    if not info:
        raise ValueError(f"Unknown satellite preset: {sat_key}")
    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={info['catnr']}&FORMAT=tle"
    try:
        from fetch_site_data import build_ssl_context
        req = urllib.request.Request(url, headers={"User-Agent": "SatPassRFLab/1.0"})
        with urllib.request.urlopen(req, timeout=6, context=build_ssl_context()) as resp:
            text = resp.read().decode("utf-8", errors="replace").strip()
        name, l1, l2 = parse_tle_block(text)
        return {
            "ok": True,
            "source": "celestrak",
            "sat_key": key,
            "name": name,
            "freq_mhz": info["freq_mhz"],
            "tle": f"{name}\n{l1}\n{l2}",
        }
    except Exception as exc:
        if key == "METEOR-M2-3":
            name, l1, l2 = parse_tle_block(FALLBACK_M23_TLE)
            return {
                "ok": True,
                "source": "fallback",
                "warning": f"CelesTrak unavailable ({exc}); using built-in Dec 2026 TLE.",
                "sat_key": key,
                "name": name,
                "freq_mhz": info["freq_mhz"],
                "tle": f"{name}\n{l1}\n{l2}",
            }
        raise ValueError(f"Could not fetch live TLE for {key} from CelesTrak ({exc}). Paste a TLE manually.")


def predict_upcoming_passes(req: dict, site_json: str = None) -> dict:
    """Propagate upcoming satellite passes over the configured antenna site."""
    import analyze_pass as atp

    tle_text = (req.get("tle") or "").strip() or FALLBACK_M23_TLE
    sat_name, l1, l2 = parse_tle_block(tle_text)
    hours = max(6.0, min(168.0, float(req.get("hours") or 72.0)))
    min_el = max(5.0, min(60.0, float(req.get("min_el") or 15.0)))
    freq_mhz = float(req.get("freq_mhz") or 137.9)
    freq_hz = freq_mhz * 1e6

    site_data = _load_site_json(site_json or SITE_JSON)
    site = site_data["site"]
    horizon = site_data["horizon"]
    ant_lat = float(site["lat"])
    ant_lon = float(site["lon"])
    ant_alt_km = (float(site["z_ground_ft"]) + float(site["default_ant_agl_ft"])) / 3.280839895013123 / 1000.0

    sat = atp.SGP4NearEarth(**atp.parse_tle(l1, l2))
    t0 = datetime.datetime.now(datetime.timezone.utc)
    if req.get("start_utc"):
        t0 = datetime.datetime.fromisoformat(str(req["start_utc"]).replace("Z", "+00:00"))

    step_s = 10
    total_steps = int((hours * 3600) // step_s)
    passes_out = []
    cur = []

    def finalize_pass(pts):
        if len(pts) < 4:
            return
        max_pt = max(pts, key=lambda x: x[2])
        if max_pt[2] < min_el:
            return
        # Re-sample finely at 5s across [start, end]
        t_s, t_e = pts[0][0], pts[-1][0]
        dur = int((t_e - t_s).total_seconds())
        secs, utcs, azs, els, rngs, dops = [], [], [], [], [], []
        bldg_els, bldg_f1s, all_els, all_f1s = [], [], [], []
        for s in range(0, dur + 1, 5):
            dt = t_s + datetime.timedelta(seconds=s)
            az, el, rng, dop = sat.az_el_range_doppler(dt, ant_lat, ant_lon, ant_alt_km, freq_hz)
            ai = int(math.floor(az)) % 360
            secs.append(s)
            utcs.append(dt.isoformat())
            azs.append(round(az, 2))
            els.append(round(el, 2))
            rngs.append(round(rng, 1))
            dops.append(round(dop, 1))
            bldg_els.append(float(horizon["bldg_el"][ai]))
            bldg_f1s.append(float(horizon["bldg_f1"][ai]))
            all_els.append(float(horizon["all_el"][ai]))
            all_f1s.append(float(horizon["all_f1"][ai]))

        min_r = min(rngs)
        fspls = [round(20.0 * math.log10(r / min_r), 2) for r in rngs]
        tca_i = rngs.index(min_r)
        max_i = els.index(max(els))
        st_az, en_az = azs[0], azs[-1]
        ns = "S→N" if (110 <= st_az <= 250) else "N→S"
        side = "E" if (15 < azs[max_i] < 165) else ("W" if (195 < azs[max_i] < 345) else "OH")
        pid = f"pred_{t_s.strftime('%Y%m%d_%H%M')}"
        passes_out.append({
            "id": pid,
            "sat_name": sat_name,
            "freq_hz": freq_hz,
            "utc_start": utcs[0],
            "utc_end": utcs[-1],
            "duration_s": dur,
            "max_el_deg": round(els[max_i], 1),
            "peak_az_deg": round(azs[max_i], 1),
            "peak_el_deg": round(els[max_i], 1),
            "start_az_deg": round(st_az, 0),
            "end_az_deg": round(en_az, 0),
            "direction": f"{ns} ({side})",
            "tca_sec": secs[tca_i],
            "peak_sec": secs[max_i],
            "tca_idx": tca_i,
            "peak_idx": max_i,
            "sec": secs,
            "utc": utcs,
            "az": azs,
            "el": els,
            "range_km": rngs,
            "doppler_hz": dops,
            "fspl_rel": fspls,
            "bldg_el": bldg_els,
            "bldg_f1": bldg_f1s,
            "all_el": all_els,
            "all_f1": all_f1s,
        })

    for k in range(total_steps + 1):
        dt = t0 + datetime.timedelta(seconds=k * step_s)
        az, el, rng, _ = sat.az_el_range_doppler(dt, ant_lat, ant_lon, ant_alt_km, freq_hz)
        if el > 3.0:
            cur.append((dt, az, el, rng))
        elif cur:
            finalize_pass(cur)
            cur = []
    if cur:
        finalize_pass(cur)

    return {"ok": True, "sat_name": sat_name, "hours": hours, "passes": passes_out[:20]}


def analyze_new_ziq_pass(req: dict, site_json: str = None, passes_dir: str = None, ziq_dirs=None) -> dict:
    """Analyze a .ziq or .wav IQ recording with a user-supplied TLE and save passes/<id>.json."""
    import numpy as np
    import analyze_pass as atp

    active_site_json = site_json or SITE_JSON
    active_passes_dir = passes_dir or PASSES_DIR
    active_ziq_dirs = ziq_dirs or [ROOT_DIR]

    ziq_path = _resolve_recording_path(req.get("ziq_file") or "", active_ziq_dirs)

    mode = (req.get("mode") or "meteor_lrpt").strip().lower()
    if mode not in VALID_SIGNAL_MODES:
        raise ValueError(f"Unsupported signal mode: {mode!r} (expected meteor_lrpt, noaa_apt, or generic_nb).")

    sat_name, l1, l2 = parse_tle_block(req.get("tle") or "")
    freq_mhz = float(req.get("freq_mhz") or 137.9)
    freq_hz = freq_mhz * 1e6
    label = (req.get("label") or "").strip()
    tag = (req.get("tag") or "Test").strip()[:32]
    notes = (req.get("notes") or "").strip()[:500]
    start_utc_raw = (req.get("start_utc") or "").strip()

    site_data = _load_site_json(active_site_json)
    site = site_data["site"]
    horizon = site_data["horizon"]
    ant_lat = float(site["lat"])
    ant_lon = float(site["lon"])
    ant_alt_km = (float(site["z_ground_ft"]) + float(site["default_ant_agl_ft"])) / 3.280839895013123 / 1000.0

    if start_utc_raw:
        try:
            nominal_ts = datetime.datetime.fromisoformat(start_utc_raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid start_utc timestamp '{start_utc_raw}'. Use ISO-8601 like 2026-12-21T01:40:22Z.") from exc
        if nominal_ts.tzinfo is None:
            nominal_ts = nominal_ts.replace(tzinfo=datetime.timezone.utc)
        else:
            nominal_ts = nominal_ts.astimezone(datetime.timezone.utc)
    else:
        nominal_ts = atp.parse_filename_utc(ziq_path)

    sat = atp.SGP4NearEarth(**atp.parse_tle(l1, l2))

    with ANALYZE_LOCK:
        old_ts, old_freq = atp.NOMINAL_FILE_TS_UTC, atp.CENTER_FREQ_HZ
        old_lat, old_lon, old_alt = atp.OBS_LAT_DEG, atp.OBS_LON_DEG, atp.OBS_ALT_KM
        try:
            atp.NOMINAL_FILE_TS_UTC = nominal_ts
            atp.CENTER_FREQ_HZ = freq_hz
            atp.OBS_LAT_DEG = ant_lat
            atp.OBS_LON_DEG = ant_lon
            atp.OBS_ALT_KM = ant_alt_km

            hdr, dur_s, freqs, psds, _clips, carrier_records = atp.scan_iq_recording(ziq_path, mode=mode)
            fit = atp.fit_doppler_time_offset(sat, carrier_records, mode=mode, allow_fallback=True)
        finally:
            atp.NOMINAL_FILE_TS_UTC, atp.CENTER_FREQ_HZ = old_ts, old_freq
            atp.OBS_LAT_DEG, atp.OBS_LON_DEG, atp.OBS_ALT_KM = old_lat, old_lon, old_alt

    n_sec = len(psds)
    t_start = nominal_ts + datetime.timedelta(seconds=fit["dt_off_s"])
    utcs_dt = [t_start + datetime.timedelta(seconds=i) for i in range(n_sec)]

    az = np.zeros(n_sec)
    el = np.zeros(n_sec)
    rng = np.zeros(n_sec)
    dop = np.zeros(n_sec)
    for i, dt in enumerate(utcs_dt):
        az[i], el[i], rng[i], dop[i] = sat.az_el_range_doppler(dt, ant_lat, ant_lon, ant_alt_km, freq_hz)

    tca_idx = int(np.argmin(rng))
    r_tca = float(rng[tca_idx])
    fspl = 20.0 * np.log10(rng / r_tca)

    dop_shifted = dop + fit["df_osc_hz"]
    n_est, noise_db, snr_db = atp.compute_pass_snr(freqs, psds, dop_shifted, mode=mode)
    rel_gain = snr_db + fspl
    peak_idx = int(np.argmax(snr_db))

    wf_half = min(120000.0, 0.48 * float(hdr["sample_rate"]))
    waterfall = build_waterfall_b64(freqs, psds, n_est, f_min_hz=-wf_half, f_max_hz=wf_half)

    az_idx = np.floor(az).astype(int) % 360
    os.makedirs(active_passes_dir, exist_ok=True)
    existing = [fn for fn in os.listdir(active_passes_dir) if fn.endswith(".json")]
    color = PASS_COLORS[len(existing) % len(PASS_COLORS)]

    base_slug = sanitize_pass_id(f"{t_start.strftime('%Y-%m-%d_%H%M')}_{label or sat_name}")
    pass_id = base_slug
    k = 2
    while os.path.exists(os.path.join(active_passes_dir, f"{pass_id}.json")):
        pass_id = f"{base_slug}_{k}"
        k += 1

    if not label:
        label = f"{sat_name} · {t_start.strftime('%b %d %H:%M')} UTC (Max {float(np.max(el)):.0f}°)"

    doppler_locked = bool(fit.get("doppler_locked", True))
    rms_val = fit.get("rms_hz")
    payload = {
        "id": pass_id,
        "label": label,
        "sat_name": sat_name,
        "ziq_file": os.path.basename(ziq_path),
        "tag": tag,
        "notes": notes,
        "mode": mode,
        "doppler_locked": doppler_locked,
        "tle_line1": l1,
        "tle_line2": l2,
        "freq_hz": float(freq_hz),
        "utc_start": utcs_dt[0].isoformat(),
        "utc_end": utcs_dt[-1].isoformat(),
        "duration_s": int(n_sec),
        "doppler_rms_hz": None if rms_val is None else round(float(rms_val), 2),
        "lo_offset_hz": round(float(fit["df_osc_hz"]), 1),
        "max_el_deg": round(float(np.max(el)), 1),
        "peak_snr_db": round(float(snr_db[peak_idx]), 2),
        "peak_rel_gain_db": round(float(rel_gain[peak_idx]), 2),
        "peak_sec": int(peak_idx),
        "peak_az_deg": round(float(az[peak_idx]), 1),
        "peak_el_deg": round(float(el[peak_idx]), 1),
        "tca_sec": int(tca_idx),
        "tca_az_deg": round(float(az[tca_idx]), 1),
        "tca_el_deg": round(float(el[tca_idx]), 1),
        "color": color,
        "sec": list(range(n_sec)),
        "utc": [dt.isoformat() for dt in utcs_dt],
        "az": [round(float(v), 2) for v in az],
        "el": [round(float(v), 2) for v in el],
        "range_km": [round(float(v), 1) for v in rng],
        "doppler_hz": [round(float(v), 1) for v in dop_shifted],
        "fspl_rel": [round(float(v), 2) for v in fspl],
        "snr_db": [round(float(v), 2) for v in snr_db],
        "noise_db": [round(float(v), 2) for v in noise_db],
        "rel_gain_db": [round(float(v), 2) for v in rel_gain],
        "bldg_el": [float(horizon["bldg_el"][int(i)]) for i in az_idx],
        "bldg_f1": [float(horizon["bldg_f1"][int(i)]) for i in az_idx],
        "all_el": [float(horizon["all_el"][int(i)]) for i in az_idx],
        "all_f1": [float(horizon["all_f1"][int(i)]) for i in az_idx],
        "waterfall": waterfall,
    }

    out_path = os.path.join(active_passes_dir, f"{pass_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    return {"ok": True, "pass_id": pass_id, "summary": pass_summary(payload)}


class StudioHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=VIEWER_DIR, **kwargs)

    @property
    def cfg(self):
        return getattr(self.server, "studio_cfg", default_studio_config())

    def guess_type(self, path):
        if path.endswith(".js") or path.endswith(".mjs"):
            return "application/javascript; charset=utf-8"
        if path.endswith(".css"):
            return "text/css; charset=utf-8"
        if path.endswith(".json"):
            return "application/json; charset=utf-8"
        return super().guess_type(path)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[satpass] {fmt % args}\n")

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, raw: bytes, content_type: str, filename: str = None, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        if filename:
            safe_name = os.path.basename(filename).replace('"', "")
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path, content_type="application/json; charset=utf-8"):
        if not os.path.isfile(path):
            self._send_json({"error": "Not found"}, status=404)
            return
        with open(path, "rb") as f:
            raw = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        req_site = (qs.get("site") or [None])[0]
        cfg = self.cfg

        if path == "/api/sites":
            return self._send_json(list_sites(cfg))

        if path == "/api/site":
            try:
                _sid, sjson, _pdir, _prot = resolve_site_paths(cfg, req_site)
            except ValueError as exc:
                return self._send_json({"error": str(exc)}, status=400)
            return self._send_file(sjson)

        if path == "/api/passes":
            try:
                _sid, _sjson, pdir, _prot = resolve_site_paths(cfg, req_site)
            except ValueError as exc:
                return self._send_json({"error": str(exc)}, status=400)
            os.makedirs(pdir, exist_ok=True)
            items = []
            for fn in sorted(os.listdir(pdir)):
                if not fn.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(pdir, fn), encoding="utf-8") as f:
                        items.append(pass_summary(json.load(f)))
                except Exception as exc:
                    sys.stderr.write(f"[satpass] skipping {fn}: {exc}\n")
            return self._send_json({"passes": items})

        if path.startswith("/api/pass/"):
            pid = urllib.parse.unquote(path[len("/api/pass/"):])
            if not PASS_ID_RE.match(pid):
                return self._send_json({"error": "Invalid pass id"}, status=400)
            try:
                _sid, _sjson, pdir, _prot = resolve_site_paths(cfg, req_site)
            except ValueError as exc:
                return self._send_json({"error": str(exc)}, status=400)
            return self._send_file(os.path.join(pdir, f"{pid}.json"))

        if path == "/api/settings":
            return self._send_json({
                "ok": True,
                "recording_dirs": load_settings(cfg)["recording_dirs"],
                "default_dirs": list(cfg.get("ziq_dirs") or [ROOT_DIR]),
            })

        if path == "/api/site/horizon":
            fmt = (qs.get("format") or ["csv"])[0]
            layer = (qs.get("layer") or ["all"])[0]
            try:
                ctype, raw, fname = export_site_horizon(cfg, req_site, fmt=fmt, layer=layer)
            except FileNotFoundError as exc:
                return self._send_json({"error": str(exc)}, status=404)
            except ValueError as exc:
                return self._send_json({"error": str(exc)}, status=400)
            return self._send_bytes(raw, ctype, filename=fname)

        if path in ("/api/ziq_files", "/api/recordings"):
            seen = set()
            files = []
            for d in _effective_recording_dirs(cfg):
                if not os.path.isdir(d):
                    continue
                folder = os.path.basename(d) or d
                for fn in sorted(os.listdir(d)):
                    low = fn.lower()
                    if low.endswith(RECORDING_EXTS):
                        fp = os.path.join(d, fn)
                        if not os.path.isfile(fp):
                            continue
                        rp = os.path.realpath(fp)
                        if rp in seen:
                            continue
                        seen.add(rp)
                        ext = os.path.splitext(fn)[1].lower().lstrip(".")
                        files.append({
                            "name": fn,
                            "path": rp,
                            "folder": folder,
                            "ext": ext,
                            "size_mb": round(os.path.getsize(fp) / (1024 * 1024), 1),
                        })
            return self._send_json({
                "files": files,
                "recording_dirs": load_settings(cfg)["recording_dirs"],
            })

        if path == "/api/tle":
            sat_key = (qs.get("sat") or ["METEOR-M2-3"])[0]
            try:
                return self._send_json(fetch_tle_for_sat(sat_key))
            except Exception as exc:
                return self._send_json({"ok": False, "error": str(exc)}, status=400)

        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        cfg = self.cfg
        try:
            body = self._read_json_body()
            if parsed.path == "/api/sites":
                return self._send_json(create_site(cfg, body), status=201)
            if parsed.path == "/api/analyze":
                _sid, sjson, pdir, _prot = resolve_site_paths(cfg, body.get("site_id"))
                return self._send_json(
                    analyze_new_ziq_pass(
                        body,
                        site_json=sjson,
                        passes_dir=pdir,
                        ziq_dirs=_effective_recording_dirs(cfg),
                    ),
                    status=200,
                )
            if parsed.path == "/api/predict":
                _sid, sjson, _pdir, _prot = resolve_site_paths(cfg, body.get("site_id"))
                return self._send_json(predict_upcoming_passes(body, site_json=sjson), status=200)
            return self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            return self._send_json({"ok": False, "error": str(exc)}, status=400)

    def do_PATCH(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        req_site = (qs.get("site") or [None])[0]
        if parsed.path == "/api/settings":
            try:
                body = self._read_json_body()
                saved = save_settings(self.cfg, body)
                return self._send_json({"ok": True, **saved})
            except Exception as exc:
                return self._send_json({"ok": False, "error": str(exc)}, status=400)
        if parsed.path == "/api/site":
            try:
                body = self._read_json_body()
                return self._send_json(update_site_config(self.cfg, req_site, body))
            except FileNotFoundError as exc:
                return self._send_json({"ok": False, "error": str(exc)}, status=404)
            except Exception as exc:
                return self._send_json({"ok": False, "error": str(exc)}, status=400)
        if not parsed.path.startswith("/api/pass/"):
            return self._send_json({"error": "Not found"}, status=404)
        pid = urllib.parse.unquote(parsed.path[len("/api/pass/"):])
        if not PASS_ID_RE.match(pid):
            return self._send_json({"error": "Invalid pass id"}, status=400)
        try:
            _sid, _sjson, pdir, _prot = resolve_site_paths(self.cfg, req_site)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, status=400)
        target = os.path.join(pdir, f"{pid}.json")
        if not os.path.isfile(target):
            return self._send_json({"error": "Pass not found"}, status=404)
        try:
            body = self._read_json_body()
            with open(target, encoding="utf-8") as f:
                data = json.load(f)
            for field, maxlen in [("label", 120), ("tag", 32), ("notes", 600), ("color", 16)]:
                if field in body and isinstance(body[field], str):
                    data[field] = body[field].strip()[:maxlen]
            with open(target, "w", encoding="utf-8") as f:
                json.dump(data, f, separators=(",", ":"))
            return self._send_json({"ok": True, "summary": pass_summary(data)})
        except Exception as exc:
            return self._send_json({"ok": False, "error": str(exc)}, status=400)

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        req_site = (qs.get("site") or [None])[0]

        if parsed.path.startswith("/api/sites/"):
            sid = urllib.parse.unquote(parsed.path[len("/api/sites/"):])
            try:
                return self._send_json(delete_site(self.cfg, sid))
            except FileNotFoundError as exc:
                return self._send_json({"ok": False, "error": str(exc)}, status=404)
            except Exception as exc:
                return self._send_json({"ok": False, "error": str(exc)}, status=400)

        if not parsed.path.startswith("/api/pass/"):
            return self._send_json({"error": "Not found"}, status=404)
        pid = urllib.parse.unquote(parsed.path[len("/api/pass/"):])
        if not PASS_ID_RE.match(pid):
            return self._send_json({"error": "Invalid pass id"}, status=400)
        try:
            _sid, _sjson, pdir, _prot = resolve_site_paths(self.cfg, req_site)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, status=400)
        target = os.path.join(pdir, f"{pid}.json")
        if not os.path.isfile(target):
            return self._send_json({"error": "Pass not found"}, status=404)
        try:
            os.remove(target)
            return self._send_json({"ok": True, "deleted": pid})
        except Exception as exc:
            return self._send_json({"ok": False, "error": str(exc)}, status=400)


def main():
    ap = argparse.ArgumentParser(description="SatPass RF Lab server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--site", default=None, help="Path to a custom site_3d.json")
    ap.add_argument("--passes-dir", default=None, help="Directory of pass JSON files for --site")
    ap.add_argument("--ziq-dir", default=None, action="append", help="Directory containing .ziq recordings (repeatable)")
    ap.add_argument("--local", action="store_true", help="Default to gitignored local/site_3d.json and local/passes/")
    args = ap.parse_args()

    cfg = default_studio_config()
    local_dir = os.path.join(ROOT_DIR, "local")
    ziq_dirs = args.ziq_dir or ([local_dir, ROOT_DIR] if args.local else [ROOT_DIR])
    cfg["ziq_dirs"] = [os.path.abspath(d) for d in ziq_dirs]

    if args.site:
        sjson = os.path.abspath(args.site)
        pdir = os.path.abspath(args.passes_dir or os.path.join(os.path.dirname(sjson), "passes"))
        cfg["extra_sites"]["custom"] = {"site_json": sjson, "passes_dir": pdir, "protected": True}
        cfg["default_site_id"] = "custom"
    elif args.local and "local" in cfg["extra_sites"]:
        cfg["default_site_id"] = "local"

    server = http.server.ThreadingHTTPServer((args.host, args.port), StudioHandler)
    server.studio_cfg = cfg
    site_list = list_sites(cfg)
    url = f"http://{args.host}:{args.port}"
    print(f"SatPass RF Lab running at {url}")
    print(f"  Sites   : {len(site_list['sites'])} available (default: {site_list['default_site_id']})")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
