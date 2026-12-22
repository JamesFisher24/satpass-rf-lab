import datetime
import io
import json
import os
import sys
import tempfile
import types
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import analyze_turnstile_pass as atp
import build_viewer_data as bvd
import turnstile_studio as ts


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
            self.assertEqual(len(data["horizon"]["bldg_el"]), 360)
            self.assertEqual(len(data["terrain"]["z_rel_ft"]), data["terrain"]["grid_n"] ** 2)

    def test_simulate_realistic_pass(self):
        with open(os.path.join(ROOT_DIR, "viewer_data", "site_3d.json"), encoding="utf-8") as f:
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
        self.cfg = {
            "site_json": os.path.join(ROOT_DIR, "viewer_data", "site_3d.json"),
            "passes_dir": os.path.join(ROOT_DIR, "passes"),
            "ziq_dirs": [ROOT_DIR],
        }

    def test_static_pages_served(self):
        st, body = invoke_handler(self.cfg, "GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(b"SatPass RF Lab", body)
        st, body = invoke_handler(self.cfg, "GET", "/lab.html")
        self.assertEqual(st, 200)
        self.assertIn(b"RF &amp; Wave Sandbox", body)

    def test_site_and_demo_pass_endpoints(self):
        st, raw = invoke_handler(self.cfg, "GET", "/api/site")
        self.assertEqual(st, 200)
        site = json.loads(raw)
        self.assertGreater(len(site["buildings"]), 0)
        self.assertEqual(len(site["horizon"]["all_el"]), 360)

        st, raw = invoke_handler(self.cfg, "GET", "/api/passes")
        self.assertEqual(st, 200)
        passes = json.loads(raw)["passes"]
        ids = [p["id"] for p in passes]
        self.assertIn("demo_meteor_m2-3", ids)

        st, raw = invoke_handler(self.cfg, "GET", "/api/pass/demo_meteor_m2-3")
        self.assertEqual(st, 200)
        p = json.loads(raw)
        self.assertTrue(p["waterfall"]["data_b64"])

    def test_predict_endpoint(self):
        st, raw = invoke_handler(
            self.cfg,
            "POST",
            "/api/predict",
            {"tle": ts.FALLBACK_M23_TLE, "hours": 48, "min_el": 15, "freq_mhz": 137.9},
        )
        self.assertEqual(st, 200)
        data = json.loads(raw)
        self.assertTrue(data["ok"])
        self.assertGreater(len(data["passes"]), 0)

    def test_path_traversal_rejected(self):
        for bad_path in ["/api/pass/..%2Fturnstile_studio.py", "/api/pass/a/b"]:
            st, raw = invoke_handler(self.cfg, "GET", bad_path)
            self.assertEqual(st, 400)
            self.assertIn("Invalid pass id", json.loads(raw)["error"])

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
        self.assertIn("configured .ziq directory", json.loads(raw)["error"])


if __name__ == "__main__":
    unittest.main()
