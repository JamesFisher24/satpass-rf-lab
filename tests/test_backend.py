import datetime
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import analyze_pass as atp
import build_viewer_data as bvd
import fetch_site_data as fsd
import satpass_lab as ts


class _DummySocket:
    def __init__(self, raw_request: bytes):
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data):
        self._wfile.write(data)

    def close(self):
        pass


def invoke_handler(studio_cfg: dict, method: str, path: str, body: dict = None):
    payload = b""
    headers = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1"]
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(payload)}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + payload

    sock = _DummySocket(raw_req)
    server = types.SimpleNamespace(studio_cfg=studio_cfg)

    class _QuietHandler(ts.StudioHandler):
        def log_message(self, fmt, *args):
            pass

    _QuietHandler(sock, ("127.0.0.1", 0), server)
    raw_resp = sock._wfile.getvalue()
    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("latin-1")
    status_code = int(status_line.split(" ", 2)[1])
    return status_code, resp_body


def invoke_handler_full(studio_cfg: dict, method: str, path: str, body: dict = None):
    payload = b""
    headers = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1"]
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(payload)}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + payload

    sock = _DummySocket(raw_req)
    server = types.SimpleNamespace(studio_cfg=studio_cfg)

    class _QuietHandler(ts.StudioHandler):
        def log_message(self, fmt, *args):
            pass

    _QuietHandler(sock, ("127.0.0.1", 0), server)
    raw_resp = sock._wfile.getvalue()
    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    head_lines = head.decode("latin-1").split("\r\n")
    status_code = int(head_lines[0].split(" ", 2)[1])
    resp_headers = {}
    for ln in head_lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, resp_body


def _write_wav_iq_int16(path: str, sr: int, iq_int16: np.ndarray):
    data = np.asarray(iq_int16, dtype="<i2").tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(data)))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 2, sr, sr * 4, 4, 16))
        f.write(b"data")
        f.write(struct.pack("<I", len(data)))
        f.write(data)


def _write_ziq_int16(path: str, sr: int, iq_int16: np.ndarray, comp: int = 0):
    raw = np.asarray(iq_int16, dtype="<i2").tobytes()
    with open(path, "wb") as f:
        f.write(b"ZIQ_")
        f.write(bytes([comp, 16]))
        f.write(sr.to_bytes(8, "little"))
        f.write((0).to_bytes(8, "little"))
        if comp == 1:
            import zstandard as zstd
            cctx = zstd.ZstdCompressor(level=1)
            f.write(cctx.compress(raw))
        else:
            f.write(raw)


class TestOrbitalAndHelpers(unittest.TestCase):
    def test_parse_tle_and_sgp4_propagation(self):
        tle = atp.parse_tle(atp.TLE_LINE1, atp.TLE_LINE2)
        sat = atp.SGP4NearEarth(**tle)
        az, el, rng, dop = sat.az_el_range_doppler(
            datetime.datetime(2026, 12, 21, 1, 45, 0, tzinfo=datetime.timezone.utc),
            40.0,
            -88.0,
            0.22,
            137.9e6,
        )
        self.assertTrue(0.0 <= az < 360.0)
        self.assertTrue(-90.0 <= el <= 90.0)
        self.assertGreater(rng, 200.0)
        self.assertLess(rng, 20000.0)
        self.assertLess(abs(dop), 10000.0)

    def test_studio_helpers(self):
        self.assertEqual(ts.sanitize_pass_id("My Pass / 90°!"), "My_Pass_90")
        dt = ts.parse_filename_utc("2026-12-21_01-40-22_1024000SPS_137900000Hz.ziq")
        self.assertEqual(dt, datetime.datetime(2026, 12, 21, 1, 40, 22, tzinfo=datetime.timezone.utc))
        name, l1, l2 = ts.parse_tle_block(ts.FALLBACK_M23_TLE)
        self.assertEqual(name, "METEOR M2-3")
        self.assertTrue(l1.startswith("1 "))
        self.assertTrue(l2.startswith("2 "))

    def test_parse_filename_utc_multiformat(self):
        expected = datetime.datetime(2026, 12, 21, 1, 40, 22, tzinfo=datetime.timezone.utc)
        cases = [
            "2026-12-21_01-40-22_1024000SPS_137900000Hz.ziq",
            "baseband_137900000Hz_01-40-22_21-12-2026.wav",
            "SDRSharp_20261221_014022Z_137900000Hz_IQ.wav",
            "gqrx_20261221_014022_137900000_250000_fc.wav",
        ]
        for fname in cases:
            self.assertEqual(atp.parse_filename_utc(fname), expected, f"failed for {fname}")
        with self.assertRaises(ValueError):
            atp.parse_filename_utc("no_timestamp_here.wav")

    def test_ziq_int16_uncompressed_and_zstd_generic_mode(self):
        sr = 64000
        dur_s = 5
        rng = np.random.default_rng(42)
        samples = rng.integers(-500, 500, size=sr * dur_s * 2, dtype=np.int16)
        tle = atp.parse_tle(*ts.parse_tle_block(ts.FALLBACK_M23_TLE)[1:])
        sat = atp.SGP4NearEarth(**tle)

        with tempfile.TemporaryDirectory() as tmp:
            for comp in (0, 1):
                path = os.path.join(tmp, f"2026-12-21_01-40-22_raw_c{comp}.ziq")
                _write_ziq_int16(path, sr, samples, comp=comp)
                hdr, got_dur, freqs, psds, clips, carriers = atp.scan_iq_recording(path, mode="generic_nb")
                self.assertEqual(hdr["bits"], 16)
                self.assertEqual(hdr["comp"], comp)
                self.assertAlmostEqual(got_dur, float(dur_s), places=3)
                self.assertEqual(psds.shape[0], dur_s)
                self.assertEqual(len(clips), dur_s)
                self.assertEqual(carriers, [])
                fit = atp.fit_doppler_time_offset(sat, carriers, mode="generic_nb", allow_fallback=True)
                self.assertFalse(fit["doppler_locked"])
                self.assertIsNone(fit["rms_hz"])
                self.assertEqual(fit["dt_off_s"], 0.0)
                self.assertEqual(len(freqs), psds.shape[1])

    def test_flat_site_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "site_3d.json")
            bvd.build_flat_site(
                out_site_json=out,
                site_name="Unit Test Site",
                lat_deg=-33.8688,
                lon_deg=151.2093,
                ground_elev_ft=120.0,
                ant_agl_ft=15.0,
            )
            with open(out, encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["site"]["name"], "Unit Test Site")
            self.assertEqual(data["buildings"], [])
            self.assertEqual(data["trees_ext"], [])
            self.assertNotIn("trees_overhead", data)
            self.assertEqual(len(data["horizon"]["bldg_el"]), 360)
            self.assertEqual(len(data["terrain"]["z_rel_ft"]), data["terrain"]["grid_n"] ** 2)

    def test_osm_site_payload_builder(self):
        lat0, lon0 = 51.5074, -0.1278
        mock_overpass = {
            "elements": [
                {"type": "node", "id": 1, "lat": lat0 + 0.00018, "lon": lon0 + 0.00015},
                {"type": "node", "id": 2, "lat": lat0 + 0.00018, "lon": lon0 + 0.00035},
                {"type": "node", "id": 3, "lat": lat0 + 0.00030, "lon": lon0 + 0.00035},
                {"type": "node", "id": 4, "lat": lat0 + 0.00030, "lon": lon0 + 0.00015},
                {
                    "type": "way",
                    "id": 100,
                    "nodes": [1, 2, 3, 4, 1],
                    "tags": {"building": "house", "building:levels": "2"},
                },
                {
                    "type": "node",
                    "id": 200,
                    "lat": lat0 - 0.00020,
                    "lon": lon0 + 0.00010,
                    "tags": {"natural": "tree", "height": "12"},
                },
            ]
        }
        payload = fsd.build_osm_site_payload(
            mock_overpass,
            lat_deg=lat0,
            lon_deg=lon0,
            site_name="Mock OSM Site",
            ant_agl_ft=10.0,
            anonymize=True,
        )
        self.assertEqual(payload["site"]["source"], "osm")
        self.assertEqual(len(payload["buildings"]), 1)
        self.assertEqual(payload["buildings"][0]["addr"], "Building #1")
        self.assertAlmostEqual(payload["buildings"][0]["roof_peak_ft"], 21.0, places=1)
        self.assertGreater(len(payload["trees_ext"]), 0)
        self.assertNotIn("trees_overhead", payload)
        self.assertGreater(max(payload["horizon"]["bldg_el"]), 5.0)
        self.assertGreater(max(payload["horizon"]["all_el"]), 5.0)

    def test_simulate_realistic_pass(self):
        with open(os.path.join(ROOT_DIR, "sites", "demo_suburban", "site_3d.json"), encoding="utf-8") as f:
            site_data = json.load(f)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "sim_pass.json")
            p = bvd.simulate_realistic_pass(site_data, out_pass_json=out, seed=20261221)
            self.assertGreaterEqual(p["duration_s"], 300)
            self.assertGreaterEqual(p["max_el_deg"], 25.0)
            rg = p["rel_gain_db"]
            max_step = max(abs(rg[i + 1] - rg[i]) for i in range(len(rg) - 1))
            self.assertLess(max_step, 5.5, f"unexpected cliff jump in rel_gain_db: {max_step:.2f} dB")
            self.assertEqual(p["waterfall"]["n_bins"], 96)
            self.assertEqual(p["waterfall"]["n_sec"], p["duration_s"])
            self.assertTrue(p["waterfall"]["data_b64"])


class TestStudioServerAPI(unittest.TestCase):
    def setUp(self):
        self._tmp_settings_dir = tempfile.TemporaryDirectory()
        self.cfg = {
            "sites_dir": os.path.join(ROOT_DIR, "sites"),
            "default_site_id": "demo_suburban",
            "ziq_dirs": [ROOT_DIR],
            "settings_json": os.path.join(self._tmp_settings_dir.name, "studio_settings.json"),
            "extra_sites": {},
        }

    def tearDown(self):
        self._tmp_settings_dir.cleanup()

    def test_static_pages_and_lab_removed(self):
        st, body = invoke_handler(self.cfg, "GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(b"SatPass RF Lab", body)
        self.assertNotIn(b"Overhead Shed Canopy", body)
        self.assertNotIn(b"lab.html", body)

        st_lab, _ = invoke_handler(self.cfg, "GET", "/lab.html")
        self.assertEqual(st_lab, 404)

    def test_ssl_context_and_no_heatmap_in_ui(self):
        import ssl
        ctx = fsd.build_ssl_context()
        self.assertIsInstance(ctx, ssl.SSLContext)

        st, body = invoke_handler(self.cfg, "GET", "/")
        self.assertEqual(st, 200)
        self.assertNotIn(b'data-layer="heatmap"', body)
        self.assertIn(b'id="ctrlHeightNum"', body)

    def test_sites_and_demo_pass_endpoints(self):
        st, raw = invoke_handler(self.cfg, "GET", "/api/sites")
        self.assertEqual(st, 200)
        data = json.loads(raw)
        self.assertEqual(data["default_site_id"], "demo_suburban")
        ids = [s["id"] for s in data["sites"]]
        self.assertIn("demo_suburban", ids)

        st, raw = invoke_handler(self.cfg, "GET", "/api/site?site=demo_suburban")
        self.assertEqual(st, 200)
        site = json.loads(raw)
        self.assertGreater(len(site["buildings"]), 0)
        self.assertNotIn("trees_overhead", site)

        st, raw = invoke_handler(self.cfg, "GET", "/api/passes?site=demo_suburban")
        self.assertEqual(st, 200)
        pids = [p["id"] for p in json.loads(raw)["passes"]]
        self.assertIn("demo_meteor_m2-3", pids)

        st, raw = invoke_handler(self.cfg, "GET", "/api/pass/demo_meteor_m2-3?site=demo_suburban")
        self.assertEqual(st, 200)
        p = json.loads(raw)
        self.assertTrue(p["waterfall"]["data_b64"])

    def test_create_predict_and_delete_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_cfg = {
                "sites_dir": tmp,
                "default_site_id": "demo_suburban",
                "ziq_dirs": [ROOT_DIR],
                "extra_sites": {
                    "demo_suburban": {
                        "site_json": os.path.join(ROOT_DIR, "sites", "demo_suburban", "site_3d.json"),
                        "passes_dir": os.path.join(ROOT_DIR, "sites", "demo_suburban", "passes"),
                        "protected": True,
                    }
                },
            }
            st, raw = invoke_handler(
                tmp_cfg,
                "POST",
                "/api/sites",
                {
                    "name": "Field Test Hill",
                    "lat": 37.7749,
                    "lon": -122.4194,
                    "ant_agl_ft": 12,
                    "ground_elev_ft": 150,
                    "source": "flat",
                },
            )
            self.assertEqual(st, 201)
            created = json.loads(raw)
            self.assertTrue(created["ok"])
            new_id = created["site"]["id"]
            self.assertFalse(created["site"]["protected"])

            st, raw = invoke_handler(
                tmp_cfg,
                "POST",
                "/api/predict",
                {"site_id": new_id, "tle": ts.FALLBACK_M23_TLE, "hours": 48, "min_el": 15, "freq_mhz": 137.9},
            )
            self.assertEqual(st, 200)
            self.assertGreater(len(json.loads(raw)["passes"]), 0)

            # Protected demo site cannot be deleted
            st, _ = invoke_handler(tmp_cfg, "DELETE", "/api/sites/demo_suburban")
            self.assertEqual(st, 400)

            # Custom site can be deleted cleanly
            st, raw = invoke_handler(tmp_cfg, "DELETE", f"/api/sites/{new_id}")
            self.assertEqual(st, 200)
            self.assertTrue(json.loads(raw)["ok"])

    def test_predict_endpoint(self):
        st, raw = invoke_handler(
            self.cfg,
            "POST",
            "/api/predict",
            {"site_id": "demo_suburban", "tle": ts.FALLBACK_M23_TLE, "hours": 48, "min_el": 15, "freq_mhz": 137.9},
        )
        self.assertEqual(st, 200)
        data = json.loads(raw)
        self.assertTrue(data["ok"])
        self.assertGreater(len(data["passes"]), 0)

    def test_path_traversal_rejected(self):
        for bad_path in [
            "/api/pass/..%2Fsatpass_lab.py",
            "/api/pass/a/b",
            "/api/site?site=..%2Flocal",
            "/api/passes?site=a/b",
        ]:
            st, _ = invoke_handler(self.cfg, "GET", bad_path)
            self.assertEqual(st, 400, f"expected 400 for {bad_path}, got {st}")

        st, _ = invoke_handler(self.cfg, "DELETE", "/api/sites/..%2Flocal")
        self.assertEqual(st, 400)

        st, raw = invoke_handler(
            self.cfg,
            "POST",
            "/api/analyze",
            {"ziq_file": "/etc/passwd", "tle": ts.FALLBACK_M23_TLE},
        )
        self.assertEqual(st, 400)
        self.assertIn(".ziq", json.loads(raw)["error"])

        st, raw = invoke_handler(
            self.cfg,
            "POST",
            "/api/analyze",
            {"ziq_file": "/tmp/not_allowed.ziq", "tle": ts.FALLBACK_M23_TLE},
        )
        self.assertEqual(st, 400)
        self.assertIn("configured recording directory", json.loads(raw)["error"])

    def test_site_antenna_profile_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_cfg = {
                "sites_dir": tmp,
                "default_site_id": "demo_suburban",
                "ziq_dirs": [ROOT_DIR],
                "settings_json": os.path.join(tmp, "studio_settings.json"),
                "extra_sites": {},
            }
            st, raw = invoke_handler(
                tmp_cfg,
                "POST",
                "/api/sites",
                {
                    "name": "Antenna Save Test",
                    "lat": 40.0,
                    "lon": -83.0,
                    "ant_agl_ft": 10,
                    "source": "flat",
                },
            )
            self.assertEqual(st, 201)
            sid = json.loads(raw)["site"]["id"]

            st, raw = invoke_handler(
                tmp_cfg,
                "PATCH",
                f"/api/site?site={sid}",
                {
                    "antenna": {
                        "antennaType": "qfh",
                        "heightFt": 18.5,
                        "groundType": "wet_soil",
                        "azRotDeg": 45,
                        "phaseDeg": 90,
                        "ampBalance": 1.0,
                        "reflector": "none",
                    }
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(json.loads(raw)["ok"])

            st, raw = invoke_handler(tmp_cfg, "GET", f"/api/site?site={sid}")
            self.assertEqual(st, 200)
            site_meta = json.loads(raw)["site"]
            self.assertEqual(site_meta["antenna"]["antennaType"], "qfh")
            self.assertEqual(site_meta["antenna"]["groundType"], "wet_soil")
            self.assertEqual(site_meta["antenna"]["azRotDeg"], 45.0)
            self.assertEqual(site_meta["default_ant_agl_ft"], 18.5)

    def test_settings_recording_dirs_and_horizon_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = os.path.join(tmp, "recs")
            os.makedirs(rec_dir)
            wav_path = os.path.join(rec_dir, "SDRSharp_20261221_014022Z_137900000Hz_IQ.wav")
            _write_wav_iq_int16(wav_path, 64000, np.zeros(64000 * 2, dtype=np.int16))

            tmp_cfg = {
                "sites_dir": os.path.join(ROOT_DIR, "sites"),
                "default_site_id": "demo_suburban",
                "ziq_dirs": [ROOT_DIR],
                "settings_json": os.path.join(tmp, "studio_settings.json"),
                "extra_sites": {},
            }

            st, _ = invoke_handler(
                tmp_cfg,
                "PATCH",
                "/api/settings",
                {"recording_dirs": [os.path.join(tmp, "does_not_exist")]},
            )
            self.assertEqual(st, 400)

            st, raw = invoke_handler(tmp_cfg, "PATCH", "/api/settings", {"recording_dirs": [rec_dir]})
            self.assertEqual(st, 200)
            self.assertTrue(json.loads(raw)["ok"])

            for endpoint in ("/api/ziq_files", "/api/recordings"):
                st, raw = invoke_handler(tmp_cfg, "GET", endpoint)
                self.assertEqual(st, 200)
                data = json.loads(raw)
                names = [f["name"] for f in data["files"]]
                self.assertIn(os.path.basename(wav_path), names)
                self.assertEqual(data["recording_dirs"], [os.path.abspath(rec_dir)])

            st, hdrs, raw = invoke_handler_full(tmp_cfg, "GET", "/api/site/horizon?site=demo_suburban&format=csv")
            self.assertEqual(st, 200)
            self.assertIn("text/csv", hdrs.get("content-type", ""))
            lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 361)
            self.assertTrue(lines[0].startswith("az_deg,bldg_el_deg,"))

            st, hdrs, raw = invoke_handler_full(tmp_cfg, "GET", "/api/site/horizon?site=demo_suburban&format=mask")
            self.assertEqual(st, 200)
            self.assertIn("text/plain", hdrs.get("content-type", ""))
            data_lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
            self.assertEqual(len(data_lines), 360)
            az0, el0 = data_lines[0].split()
            az359, el359 = data_lines[359].split()
            self.assertEqual(int(az0), 0)
            self.assertEqual(int(az359), 359)
            float(el0)
            float(el359)

    def test_wav_noaa_apt_end_to_end_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = os.path.join(tmp, "recs")
            os.makedirs(rec_dir)
            tmp_cfg = {
                "sites_dir": tmp,
                "default_site_id": "demo_suburban",
                "ziq_dirs": [],
                "settings_json": os.path.join(tmp, "studio_settings.json"),
                "extra_sites": {},
            }

            st, raw = invoke_handler(
                tmp_cfg,
                "POST",
                "/api/sites",
                {
                    "name": "APT Test Station",
                    "lat": 40.08,
                    "lon": -82.94,
                    "ant_agl_ft": 10,
                    "ground_elev_ft": 800,
                    "source": "flat",
                },
            )
            self.assertEqual(st, 201)
            sid = json.loads(raw)["site"]["id"]

            # Find a real high-elevation pass near TCA using deterministic start time
            st, raw = invoke_handler(
                tmp_cfg,
                "POST",
                "/api/predict",
                {
                    "site_id": sid,
                    "tle": ts.FALLBACK_M23_TLE,
                    "start_utc": "2026-12-21T00:00:00Z",
                    "hours": 48,
                    "min_el": 25,
                    "freq_mhz": 137.9,
                },
            )
            self.assertEqual(st, 200)
            pred_pass = json.loads(raw)["passes"][0]
            tca_utc = datetime.datetime.fromisoformat(pred_pass["utc"][pred_pass["tca_idx"]])
            t_start = (tca_utc - datetime.timedelta(seconds=20)).replace(microsecond=0)

            # Synthesize a 40s 64 kSPS int16 I/Q WAV with FM carrier following exact Doppler + 350 Hz LO offset
            sr = 64000
            dur_s = 40
            lo_offset_hz = 350.0
            _, l1, l2 = ts.parse_tle_block(ts.FALLBACK_M23_TLE)
            sat = atp.SGP4NearEarth(**atp.parse_tle(l1, l2))
            alt_km = 810.0 / 3.280839895013123 / 1000.0
            sec_dops = np.array([
                sat.az_el_range_doppler(t_start + datetime.timedelta(seconds=s), 40.08, -82.94, alt_km, 137.9e6)[3]
                for s in range(dur_s + 1)
            ], dtype=np.float64)
            t_samples = np.arange(sr * dur_s, dtype=np.float64) / float(sr)
            f_inst = np.interp(t_samples, np.arange(dur_s + 1, dtype=np.float64), sec_dops) + lo_offset_hz
            phase = np.cumsum(2.0 * np.pi * f_inst / float(sr))
            rng = np.random.default_rng(7)
            iq = 8000.0 * np.exp(1j * phase) + 120.0 * (rng.standard_normal(len(phase)) + 1j * rng.standard_normal(len(phase)))
            interleaved = np.empty(len(phase) * 2, dtype=np.int16)
            interleaved[0::2] = np.clip(np.round(iq.real), -32767, 32767).astype(np.int16)
            interleaved[1::2] = np.clip(np.round(iq.imag), -32767, 32767).astype(np.int16)

            fname = f"SDRSharp_{t_start.strftime('%Y%m%d_%H%M%S')}Z_137900000Hz_IQ.wav"
            wav_path = os.path.join(rec_dir, fname)
            _write_wav_iq_int16(wav_path, sr, interleaved)

            st, _ = invoke_handler(tmp_cfg, "PATCH", "/api/settings", {"recording_dirs": [rec_dir]})
            self.assertEqual(st, 200)

            st, raw = invoke_handler(
                tmp_cfg,
                "POST",
                "/api/analyze",
                {
                    "site_id": sid,
                    "ziq_file": wav_path,
                    "mode": "noaa_apt",
                    "freq_mhz": 137.9,
                    "tle": ts.FALLBACK_M23_TLE,
                    "label": "Synthetic APT Carrier",
                },
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            res = json.loads(raw)
            self.assertTrue(res["ok"])
            summary = res["summary"]
            self.assertEqual(summary["mode"], "noaa_apt")
            self.assertTrue(summary["doppler_locked"])
            self.assertIsNotNone(summary["doppler_rms_hz"])
            self.assertLess(summary["doppler_rms_hz"], 150.0)
            self.assertLess(abs(summary["lo_offset_hz"] - lo_offset_hz), 150.0)

            st, raw = invoke_handler(tmp_cfg, "GET", f"/api/pass/{res['pass_id']}?site={sid}")
            self.assertEqual(st, 200)
            pass_data = json.loads(raw)
            self.assertEqual(pass_data["waterfall"]["n_bins"], 96)
            self.assertEqual(pass_data["waterfall"]["n_sec"], dur_s)
            self.assertTrue(pass_data["waterfall"]["data_b64"])


if __name__ == "__main__":
    unittest.main()
