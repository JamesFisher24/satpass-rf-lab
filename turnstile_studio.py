#!/usr/bin/env python3
"""Local HTTP server for SatPass RF Lab.

Serves the offline Three.js web interface from viewer/ and REST APIs for:
  - GET    /api/site
  - GET    /api/passes
  - GET    /api/pass/<pass_id>
  - PATCH  /api/pass/<pass_id>
  - DELETE /api/pass/<pass_id>
  - GET    /api/ziq_files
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
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
VIEWER_DIR = os.path.join(ROOT_DIR, "viewer")
SITE_JSON = os.path.join(ROOT_DIR, "viewer_data", "site_3d.json")
PASSES_DIR = os.path.join(ROOT_DIR, "passes")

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
    return {
        "site_json": SITE_JSON,
        "passes_dir": PASSES_DIR,
        "ziq_dirs": [ROOT_DIR],
    }


def _resolve_ziq_path(ziq_input: str, ziq_dirs) -> str:
    ziq_input = (ziq_input or "").strip()
    if not ziq_input:
        raise ValueError("Missing ziq_file.")
    if not ziq_input.lower().endswith(".ziq"):
        raise ValueError("Only .ziq files are allowed.")

    allowed_roots = [os.path.realpath(d) for d in ziq_dirs]
    candidates = [ziq_input] if os.path.isabs(ziq_input) else [os.path.join(d, ziq_input) for d in ziq_dirs]

    for cand in candidates:
        real_cand = os.path.realpath(cand)
        if any(os.path.commonpath([real_cand, root]) == root for root in allowed_roots):
            if os.path.isfile(real_cand):
                return real_cand
            raise ValueError(f"File not found: {ziq_input}")

    raise ValueError("ziq_file must be located inside a configured .ziq directory.")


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
    """Parse SatDump-style YYYY-MM-DD_HH-MM-SS timestamp from filename (UTC)."""
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})", os.path.basename(filename))
    if not m:
        raise ValueError(f"Could not parse UTC timestamp YYYY-MM-DD_HH-MM-SS from filename: {filename}")
    y, mo, d, h, mi, s = [int(x) for x in m.groups()]
    return datetime.datetime(y, mo, d, h, mi, s, tzinfo=datetime.timezone.utc)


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
        req = urllib.request.Request(url, headers={"User-Agent": "SatPassRFLab/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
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
    import analyze_turnstile_pass as atp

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
    """Analyze a .ziq recording with a user-supplied TLE and save passes/<id>.json."""
    import numpy as np
    import analyze_turnstile_pass as atp

    active_site_json = site_json or SITE_JSON
    active_passes_dir = passes_dir or PASSES_DIR
    active_ziq_dirs = ziq_dirs or [ROOT_DIR]

    ziq_path = _resolve_ziq_path(req.get("ziq_file") or "", active_ziq_dirs)

    sat_name, l1, l2 = parse_tle_block(req.get("tle") or "")
    freq_mhz = float(req.get("freq_mhz") or 137.9)
    freq_hz = freq_mhz * 1e6
    label = (req.get("label") or "").strip()
    tag = (req.get("tag") or "Test").strip()[:32]
    notes = (req.get("notes") or "").strip()[:500]

    site_data = _load_site_json(active_site_json)
    site = site_data["site"]
    horizon = site_data["horizon"]
    ant_lat = float(site["lat"])
    ant_lon = float(site["lon"])
    ant_alt_km = (float(site["z_ground_ft"]) + float(site["default_ant_agl_ft"])) / 3.280839895013123 / 1000.0

    nominal_ts = parse_filename_utc(ziq_path)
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

            _hdr, dur_s, freqs, psds, _clips, carrier_records = atp.scan_ziq(ziq_path)
            if len(carrier_records) < 5:
                raise ValueError("Insufficient carrier detections in recording to lock Doppler.")
            fit = atp.fit_doppler_time_offset(sat, carrier_records)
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

    noise_m = ((freqs >= -320000.0) & (freqs <= -230000.0)) | ((freqs >= 200000.0) & (freqs <= 320000.0))
    n_est = np.median(psds[:, noise_m], axis=1)
    noise_db = 10.0 * np.log10(n_est)
    s_only = np.zeros(n_sec)
    dop_shifted = dop + fit["df_osc_hz"]
    for i in range(n_sec):
        fc = dop_shifted[i]
        sig_m = (np.abs(freqs - fc) <= 30000.0) & (np.abs(freqs) >= 1500.0)
        s_only[i] = max(float(np.mean(psds[i, sig_m])) - float(n_est[i]), 1e-3)
    snr_db = 10.0 * np.log10(s_only / n_est)
    rel_gain = snr_db + fspl
    peak_idx = int(np.argmax(snr_db))

    waterfall = build_waterfall_b64(freqs, psds, n_est)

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

    payload = {
        "id": pass_id,
        "label": label,
        "sat_name": sat_name,
        "ziq_file": os.path.basename(ziq_path),
        "tag": tag,
        "notes": notes,
        "tle_line1": l1,
        "tle_line2": l2,
        "freq_hz": float(freq_hz),
        "utc_start": utcs_dt[0].isoformat(),
        "utc_end": utcs_dt[-1].isoformat(),
        "duration_s": int(n_sec),
        "doppler_rms_hz": round(float(fit["rms_hz"]), 2),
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
        sys.stderr.write(f"[studio] {fmt % args}\n")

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
        cfg = self.cfg

        if path == "/api/site":
            return self._send_file(cfg["site_json"])

        if path == "/api/passes":
            pdir = cfg["passes_dir"]
            os.makedirs(pdir, exist_ok=True)
            items = []
            for fn in sorted(os.listdir(pdir)):
                if not fn.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(pdir, fn), encoding="utf-8") as f:
                        items.append(pass_summary(json.load(f)))
                except Exception as exc:
                    sys.stderr.write(f"[studio] skipping {fn}: {exc}\n")
            return self._send_json({"passes": items})

        if path.startswith("/api/pass/"):
            pid = urllib.parse.unquote(path[len("/api/pass/"):])
            if not PASS_ID_RE.match(pid):
                return self._send_json({"error": "Invalid pass id"}, status=400)
            return self._send_file(os.path.join(cfg["passes_dir"], f"{pid}.json"))

        if path == "/api/ziq_files":
            seen = set()
            files = []
            for d in cfg["ziq_dirs"]:
                if not os.path.isdir(d):
                    continue
                for fn in sorted(os.listdir(d)):
                    if fn.lower().endswith(".ziq"):
                        fp = os.path.join(d, fn)
                        rp = os.path.realpath(fp)
                        if rp in seen:
                            continue
                        seen.add(rp)
                        files.append({
                            "name": fn,
                            "size_mb": round(os.path.getsize(fp) / (1024 * 1024), 1),
                        })
            return self._send_json({"files": files})

        if path == "/api/tle":
            qs = urllib.parse.parse_qs(parsed.query)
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
            if parsed.path == "/api/analyze":
                return self._send_json(
                    analyze_new_ziq_pass(
                        body,
                        site_json=cfg["site_json"],
                        passes_dir=cfg["passes_dir"],
                        ziq_dirs=cfg["ziq_dirs"],
                    ),
                    status=200,
                )
            if parsed.path == "/api/predict":
                return self._send_json(predict_upcoming_passes(body, site_json=cfg["site_json"]), status=200)
            return self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            return self._send_json({"ok": False, "error": str(exc)}, status=400)

    def do_PATCH(self):
        parsed = urllib.parse.urlparse(self.path)
        if not parsed.path.startswith("/api/pass/"):
            return self._send_json({"error": "Not found"}, status=404)
        pid = urllib.parse.unquote(parsed.path[len("/api/pass/"):])
        if not PASS_ID_RE.match(pid):
            return self._send_json({"error": "Invalid pass id"}, status=400)
        target = os.path.join(self.cfg["passes_dir"], f"{pid}.json")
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
        if not parsed.path.startswith("/api/pass/"):
            return self._send_json({"error": "Not found"}, status=404)
        pid = urllib.parse.unquote(parsed.path[len("/api/pass/"):])
        if not PASS_ID_RE.match(pid):
            return self._send_json({"error": "Invalid pass id"}, status=400)
        target = os.path.join(self.cfg["passes_dir"], f"{pid}.json")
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
    ap.add_argument("--site", default=None, help="Path to site_3d.json")
    ap.add_argument("--passes-dir", default=None, help="Directory of pass JSON files")
    ap.add_argument("--ziq-dir", default=None, action="append", help="Directory containing .ziq recordings (repeatable)")
    ap.add_argument("--local", action="store_true", help="Use gitignored local/site_3d.json and local/passes/")
    args = ap.parse_args()

    local_dir = os.path.join(ROOT_DIR, "local")
    if args.local:
        site_json = args.site or os.path.join(local_dir, "site_3d.json")
        passes_dir = args.passes_dir or os.path.join(local_dir, "passes")
        ziq_dirs = args.ziq_dir or [local_dir, ROOT_DIR]
    else:
        site_json = args.site or SITE_JSON
        passes_dir = args.passes_dir or PASSES_DIR
        ziq_dirs = args.ziq_dir or [ROOT_DIR]

    if not os.path.isfile(site_json):
        sys.stderr.write(
            f"Warning: {site_json} not found. Run 'python3 build_viewer_data.py --demo' "
            "or 'python3 build_viewer_data.py --flat-site ...' first.\n"
        )

    server = http.server.ThreadingHTTPServer((args.host, args.port), StudioHandler)
    server.studio_cfg = {
        "site_json": os.path.abspath(site_json),
        "passes_dir": os.path.abspath(passes_dir),
        "ziq_dirs": [os.path.abspath(d) for d in ziq_dirs],
    }
    url = f"http://{args.host}:{args.port}"
    print(f"SatPass RF Lab running at {url}")
    print(f"  Site   : {server.studio_cfg['site_json']}")
    print(f"  Passes : {server.studio_cfg['passes_dir']}")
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
