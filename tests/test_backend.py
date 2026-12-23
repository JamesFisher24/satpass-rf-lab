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
import fetch_site_data as fsd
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
        self.cfg = {
            "sites_dir": os.path.join(ROOT_DIR, "sites"),
            "default_site_id": "demo_suburban",
            "ziq_dirs": [ROOT_DIR],
            "extra_sites": {},
        }

    def test_static_pages_and_lab_removed(self):
        st, body = invoke_handler(self.cfg, "GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(b"SatPass RF Lab", body)
        self.assertNotIn(b"Overhead Shed Canopy", body)
        self.assertNotIn(b"lab.html", body)

        st_lab, _ = invoke_handler(self.cfg, "GET", "/lab.html")
        self.assertEqual(st_lab, 404)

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
            "/api/pass/..%2Fturnstile_studio.py",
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
        self.assertIn("configured .ziq directory", json.loads(raw)["error"])


if __name__ == "__main__":
    unittest.main()
