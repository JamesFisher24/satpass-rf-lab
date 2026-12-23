#!/usr/bin/env python3
"""Fetch public-domain USGS 3DEP EPT LiDAR (.laz) and FEMA USA Structures footprints.

Uses only the Python standard library.

Example:
  python3 fetch_site_data.py --lat 40.08 --lon -82.93 --radius-ft 500 --out-dir local/site_raw
"""

import argparse
import json
import math
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request

FEMA_URL = (
    "https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/"
    "USA_Structures_View/FeatureServer/0/query"
)
USGS_INDEX_URL = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
USGS_EPT_BASE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

R_EARTH_3857 = 6378137.0
M2FT = 3.280839895013123
C_MPS = 299792458.0
USER_AGENT = "SatPassRFLab/1.0"


def ll_to_3857(lat_deg: float, lon_deg: float):
    x = R_EARTH_3857 * math.radians(lon_deg)
    y = R_EARTH_3857 * math.log(math.tan(math.pi / 4.0 + math.radians(lat_deg) / 2.0))
    return x, y


def build_ssl_context() -> ssl.SSLContext:
    """Build an SSL context using certifi or standard OS CA bundles (fixes macOS Python SSL)."""
    try:
        import certifi
        cafile = certifi.where()
        if cafile and os.path.isfile(cafile):
            return ssl.create_default_context(cafile=cafile)
    except Exception:
        pass

    default_ca = ssl.get_default_verify_paths().cafile
    if not (default_ca and os.path.isfile(default_ca)):
        for candidate in (
            "/etc/ssl/cert.pem",
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/tls/certs/ca-bundle.crt",
        ):
            if os.path.isfile(candidate):
                return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


def _http_get_bytes(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    import time
    ctx = build_ssl_context()
    last_exc = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise last_exc


def _http_get_json(url: str, timeout: int = 30) -> dict:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


def _point_in_ring(lon: float, lat: float, ring) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_geometry(lon: float, lat: float, geom: dict) -> bool:
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Polygon":
        if not coords:
            return False
        if not _point_in_ring(lon, lat, coords[0]):
            return False
        return not any(_point_in_ring(lon, lat, hole) for hole in coords[1:])
    if gtype == "MultiPolygon":
        for poly in coords:
            if poly and _point_in_ring(lon, lat, poly[0]):
                if not any(_point_in_ring(lon, lat, hole) for hole in poly[1:]):
                    return True
    return False


def find_ept_datasets(lat_deg: float, lon_deg: float, cache_path: str = "/tmp/usgs_resources.geojson"):
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            index = json.load(f)
    else:
        print(f"Downloading USGS EPT boundary index from {USGS_INDEX_URL} ...")
        raw = _http_get_bytes(USGS_INDEX_URL, timeout=45)
        with open(cache_path, "wb") as f:
            f.write(raw)
        index = json.loads(raw.decode("utf-8"))

    matches = []
    for feat in index.get("features", []):
        geom = feat.get("geometry") or {}
        if _point_in_geometry(lon_deg, lat_deg, geom):
            props = feat.get("properties") or {}
            name = props.get("name") or props.get("id")
            if not name:
                continue
            count = int(props.get("count") or 0)
            matches.append((name, count, props.get("url") or f"{USGS_EPT_BASE}/{name}/ept.json"))

    # Prefer newest year encoded in name, then largest point count
    def sort_key(item):
        name, count, _ = item
        import re
        years = [int(y) for y in re.findall(r"(20\d{2})", name)]
        yr = max(years) if years else 0
        return (yr, count)

    matches.sort(key=sort_key, reverse=True)
    return matches


def _node_overlaps_xy(bounds, d, x, y, target_xmin, target_ymin, target_xmax, target_ymax):
    xmin, ymin, _zmin, xmax, ymax, _zmax = bounds
    span_x = (xmax - xmin) / (1 << d)
    span_y = (ymax - ymin) / (1 << d)
    nx0 = xmin + x * span_x
    nx1 = nx0 + span_x
    ny0 = ymin + y * span_y
    ny1 = ny0 + span_y
    return not (nx1 < target_xmin or nx0 > target_xmax or ny1 < target_ymin or ny0 > target_ymax)


def fetch_ept_nodes(dataset_name: str, lat_deg: float, lon_deg: float, radius_ft: float,
                    out_ept_dir: str, max_depth: int = None, max_nodes: int = 120):
    os.makedirs(out_ept_dir, exist_ok=True)
    base = f"{USGS_EPT_BASE}/{dataset_name}"
    ept_meta = _http_get_json(f"{base}/ept.json", timeout=30)
    bounds = ept_meta["bounds"]
    srs = ept_meta.get("srs") or {}
    print(
        f"EPT dataset: {dataset_name} | pts={ept_meta.get('points', 0):,} | "
        f"srs={srs.get('authority')}:{srs.get('horizontal')}"
    )

    ax0, ay0 = ll_to_3857(lat_deg, lon_deg)
    cos_lat = math.cos(math.radians(lat_deg))
    r_m = radius_ft / M2FT / max(cos_lat, 1e-6)
    tx0, ty0, tx1, ty1 = ax0 - r_m, ay0 - r_m, ax0 + r_m, ay0 + r_m

    selected = []
    hier_queue = ["0-0-0-0"]
    seen_hier = set()

    while hier_queue:
        hkey = hier_queue.pop(0)
        if hkey in seen_hier:
            continue
        seen_hier.add(hkey)
        hdata = _http_get_json(f"{base}/ept-hierarchy/{hkey}.json", timeout=30)
        for key, cnt in hdata.items():
            d, x, y, z = [int(v) for v in key.split("-")]
            if max_depth is not None and d > max_depth:
                continue
            if not _node_overlaps_xy(bounds, d, x, y, tx0, ty0, tx1, ty1):
                continue
            if cnt == -1:
                if max_depth is None or d < max_depth:
                    hier_queue.append(key)
            elif cnt > 0:
                selected.append((d, x, y, z, key, cnt))

    # Deduplicate and keep shallower nodes first if max_nodes is exceeded
    uniq = {}
    for item in selected:
        uniq[item[4]] = item
    nodes = sorted(uniq.values(), key=lambda t: (t[0], -t[5]))
    if len(nodes) > max_nodes:
        print(f"Warning: {len(nodes)} overlapping nodes exceeds --max-nodes={max_nodes}; keeping shallowest {max_nodes}.")
        nodes = nodes[:max_nodes]

    print(f"Selected {len(nodes)} overlapping EPT .laz nodes (total ~{sum(n[5] for n in nodes):,} pts)")
    downloaded = 0
    total_bytes = 0
    for _d, _x, _y, _z, key, _cnt in nodes:
        out_path = os.path.join(out_ept_dir, f"{key}.laz")
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            total_bytes += os.path.getsize(out_path)
            continue
        data = _http_get_bytes(f"{base}/ept-data/{key}.laz", timeout=60)
        with open(out_path, "wb") as f:
            f.write(data)
        downloaded += 1
        total_bytes += len(data)

    print(
        f"EPT ready in {out_ept_dir}: {downloaded} newly downloaded, "
        f"{len(nodes)} total ({total_bytes / (1024 * 1024):.2f} MB)"
    )
    return ept_meta, len(nodes)


def fetch_fema_buildings(lat_deg: float, lon_deg: float, radius_ft: float, out_fema_json: str):
    pad_ft = radius_ft + 100.0
    lat_deg_pad = pad_ft / 364000.0
    lon_deg_pad = pad_ft / (364000.0 * max(math.cos(math.radians(lat_deg)), 1e-6))
    xmin = lon_deg - lon_deg_pad
    xmax = lon_deg + lon_deg_pad
    ymin = lat_deg - lat_deg_pad
    ymax = lat_deg + lat_deg_pad

    params = urllib.parse.urlencode({
        "where": "1=1",
        "geometry": f"{xmin:.7f},{ymin:.7f},{xmax:.7f},{ymax:.7f}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "BUILD_ID,PROP_ADDR,OCC_CLS,PRIM_OCC,SQFEET",
        "outSR": "4326",
        "f": "json",
    })
    url = f"{FEMA_URL}?{params}"
    data = _http_get_json(url, timeout=30)
    if "error" in data:
        raise RuntimeError(f"FEMA ArcGIS API error: {data['error']}")
    os.makedirs(os.path.dirname(os.path.abspath(out_fema_json)), exist_ok=True)
    with open(out_fema_json, "w", encoding="utf-8") as f:
        json.dump(data, f)
    n_feat = len(data.get("features") or [])
    print(f"Saved {n_feat} FEMA building footprints to {out_fema_json}")
    return data


def _parse_osm_height_ft(tags: dict) -> float:
    raw = str(tags.get("height") or "").strip().lower()
    if raw:
        try:
            if raw.endswith("ft"):
                return max(6.0, min(400.0, float(raw[:-2].strip())))
            if raw.endswith("'"):
                return max(6.0, min(400.0, float(raw[:-1].strip())))
            val_m = float(raw.replace("m", "").strip())
            return max(6.0, min(400.0, val_m * M2FT))
        except ValueError:
            pass

    lvls = str(tags.get("building:levels") or "").strip()
    if lvls:
        try:
            return max(8.0, min(400.0, float(lvls) * 10.5))
        except ValueError:
            pass

    btype = str(tags.get("building") or "").lower()
    if btype in ("garage", "garages", "shed", "carport", "hut"):
        return 13.0
    if btype in ("apartments", "commercial", "retail", "office", "hotel", "industrial", "warehouse", "school"):
        return 32.0
    return 22.0


def _osm_building_label(tags: dict, idx: int, anonymize: bool) -> str:
    if anonymize:
        return f"Building #{idx}"
    name = str(tags.get("name") or "").strip()
    if name:
        return name
    hn = str(tags.get("addr:housenumber") or "").strip()
    st = str(tags.get("addr:street") or "").strip()
    if hn or st:
        return f"{hn} {st}".strip()
    return f"Building #{idx}"


def _poly_area_sqft(poly_xy) -> float:
    area = 0.0
    n = len(poly_xy) - 1
    for i in range(n):
        x0, y0 = poly_xy[i]
        x1, y1 = poly_xy[i + 1]
        area += x0 * y1 - x1 * y0
    return abs(area) * 0.5


def _sample_edge_pts_xy(poly_xy, step_ft: float = 4.0):
    pts = []
    for i in range(len(poly_xy) - 1):
        x0, y0 = poly_xy[i]
        x1, y1 = poly_xy[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        n_steps = max(2, int(math.ceil(seg_len / step_ft)))
        for k in range(n_steps):
            t = k / n_steps
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return pts


def _point_in_xy_ring(px: float, py: float, poly_xy) -> bool:
    inside = False
    n = len(poly_xy)
    j = n - 1
    for i in range(n):
        xi, yi = poly_xy[i]
        xj, yj = poly_xy[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def build_osm_site_payload(overpass_data: dict, lat_deg: float, lon_deg: float, site_name: str,
                           ant_agl_ft: float = 10.0, ground_elev_ft: float = 0.0,
                           freq_hz: float = 137.9e6, anonymize: bool = False,
                           radius_ft: float = 380.0, grid_n: int = 25) -> dict:
    """Convert raw Overpass API JSON into a Turnstile/SatPass site_3d.json dict (stdlib only)."""
    import random

    elements = overpass_data.get("elements") or []
    nodes = {}
    for el in elements:
        if el.get("type") == "node" and "lat" in el and "lon" in el:
            nodes[el["id"]] = (float(el["lat"]), float(el["lon"]))

    ax0, ay0 = ll_to_3857(lat_deg, lon_deg)
    cos_lat = math.cos(math.radians(lat_deg))
    lam_ft = (C_MPS / freq_hz) * M2FT

    def ll_to_enu_ft(la: float, lo: float):
        x, y = ll_to_3857(la, lo)
        return (x - ax0) * cos_lat * M2FT, (y - ay0) * cos_lat * M2FT

    bldg_el_hz = [0.0] * 360
    bldg_f1_hz = [0.0] * 360
    all_el_hz = [0.0] * 360
    all_f1_hz = [0.0] * 360

    def update_hz(e_ft: float, n_ft: float, h_ft: float, is_bldg: bool):
        dist = math.hypot(e_ft, n_ft)
        if dist < 5.0:
            return
        az = math.degrees(math.atan2(e_ft, n_ft)) % 360.0
        ai = int(math.floor(az)) % 360
        dz = h_ft - ant_agl_ft
        el_v = max(0.0, math.degrees(math.atan2(dz, dist)))
        f1_v = max(0.0, math.degrees(math.atan2(dz + 0.6 * math.sqrt(lam_ft * dist), dist)))
        if el_v > all_el_hz[ai]:
            all_el_hz[ai] = el_v
        if f1_v > all_f1_hz[ai]:
            all_f1_hz[ai] = f1_v
        if is_bldg:
            if el_v > bldg_el_hz[ai]:
                bldg_el_hz[ai] = el_v
            if f1_v > bldg_f1_hz[ai]:
                bldg_f1_hz[ai] = f1_v

    buildings_out = []
    tree_pts = []
    rng = random.Random(20261222)
    bldg_idx = 0

    for el in elements:
        etype = el.get("type")
        tags = el.get("tags") or {}

        # Individual OSM trees
        if etype == "node" and tags.get("natural") == "tree":
            e_ft, n_ft = ll_to_enu_ft(float(el["lat"]), float(el["lon"]))
            dist = math.hypot(e_ft, n_ft)
            if 5.0 <= dist <= 360.0:
                raw_h = str(tags.get("height") or "").strip().lower().replace("m", "")
                try:
                    top_h = max(14.0, min(90.0, float(raw_h) * M2FT))
                except ValueError:
                    top_h = rng.uniform(26.0, 44.0)
                cr = rng.uniform(8.0, 14.0)
                for _ in range(28):
                    rp = cr * math.sqrt(rng.random())
                    th = rng.random() * 2.0 * math.pi
                    pe = e_ft + rp * math.cos(th)
                    pn = n_ft + rp * math.sin(th)
                    if 5.0 <= math.hypot(pe, pn) <= 360.0:
                        frac = max(0.0, 1.0 - (rp / cr) ** 2)
                        ph = top_h * (0.45 + 0.55 * math.sqrt(frac)) * rng.uniform(0.86, 1.02)
                        tree_pts.extend([round(pe, 1), round(pn, 1), round(ph, 1)])
                        update_hz(pe, pn, ph, is_bldg=False)
            continue

        if etype != "way":
            continue
        nds = el.get("nodes") or []
        if len(nds) < 3:
            continue

        # Buildings
        if tags.get("building") and nds[0] == nds[-1] and len(nds) >= 4:
            poly = []
            valid = True
            for nid in nds:
                if nid not in nodes:
                    valid = False
                    break
                pe, pn = ll_to_enu_ft(nodes[nid][0], nodes[nid][1])
                poly.append([round(pe, 2), round(pn, 2)])
            if not valid or len(poly) < 4:
                continue

            cx = sum(p[0] for p in poly[:-1]) / (len(poly) - 1)
            cy = sum(p[1] for p in poly[:-1]) / (len(poly) - 1)
            ctr_dist = math.hypot(cx, cy)
            if ctr_dist > radius_ft:
                continue
            if _point_in_xy_ring(0.0, 0.0, poly):
                continue

            edge_pts = _sample_edge_pts_xy(poly, step_ft=4.0)
            min_dist = min(math.hypot(px, py) for px, py in edge_pts)
            if min_dist < 5.0:
                continue

            roof_peak = _parse_osm_height_ft(tags)
            roof_med = round(roof_peak * 0.85, 1)
            bldg_idx += 1

            azs = []
            els = []
            f1s = []
            for px, py in edge_pts:
                d = max(1.0, math.hypot(px, py))
                az = math.degrees(math.atan2(px, py)) % 360.0
                dz = roof_peak - ant_agl_ft
                el_v = max(0.0, math.degrees(math.atan2(dz, d)))
                f1_v = max(0.0, math.degrees(math.atan2(dz + 0.6 * math.sqrt(lam_ft * d), d)))
                azs.append(az)
                els.append(el_v)
                f1s.append(f1_v)
                update_hz(px, py, roof_peak, is_bldg=True)

            s_sin = sum(math.sin(math.radians(a)) for a in azs)
            s_cos = sum(math.cos(math.radians(a)) for a in azs)
            az_ctr = math.degrees(math.atan2(s_sin, s_cos)) % 360.0
            d_azs = [((a - az_ctr + 180.0) % 360.0) - 180.0 for a in azs]
            az_min = (az_ctr + min(d_azs)) % 360.0
            az_max = (az_ctr + max(d_azs)) % 360.0

            btype = str(tags.get("building") or "yes").lower()
            occ_cls = "Residential" if btype in ("house", "detached", "residential", "apartments", "semidetached_house", "terrace", "yes") else btype.title()

            buildings_out.append({
                "id": bldg_idx if anonymize else int(el.get("id") or bldg_idx),
                "addr": _osm_building_label(tags, bldg_idx, anonymize),
                "occ_cls": occ_cls,
                "prim_occ": btype.replace("_", " ").title(),
                "sqfeet": round(_poly_area_sqft(poly), 0),
                "poly_xy": poly,
                "cx": round(cx, 1),
                "cy": round(cy, 1),
                "base_z_rel_ft": 0.0,
                "roof_med_ft": roof_med,
                "roof_peak_ft": round(roof_peak, 1),
                "min_dist_ft": round(min_dist, 1),
                "ctr_dist_ft": round(ctr_dist, 1),
                "az_ctr": round(az_ctr, 1),
                "az_min": round(az_min, 1),
                "az_max": round(az_max, 1),
                "el_max_deg": round(max(els), 1),
                "el_f1_max_deg": round(max(f1s), 1),
            })
            continue

        # Tree rows & woodland polygons
        nat = tags.get("natural")
        lu = tags.get("landuse")
        if nat == "tree_row":
            for nid in nds:
                if nid not in nodes:
                    continue
                pe, pn = ll_to_enu_ft(nodes[nid][0], nodes[nid][1])
                if 5.0 <= math.hypot(pe, pn) <= 360.0:
                    top_h = rng.uniform(26.0, 44.0)
                    for _ in range(18):
                        oe = pe + rng.uniform(-9.0, 9.0)
                        on = pn + rng.uniform(-9.0, 9.0)
                        oh = top_h * rng.uniform(0.55, 1.0)
                        if 5.0 <= math.hypot(oe, on) <= 360.0:
                            tree_pts.extend([round(oe, 1), round(on, 1), round(oh, 1)])
                            update_hz(oe, on, oh, is_bldg=False)
        elif (nat == "wood" or lu == "forest") and nds[0] == nds[-1] and len(nds) >= 4:
            poly = []
            for nid in nds:
                if nid in nodes:
                    pe, pn = ll_to_enu_ft(nodes[nid][0], nodes[nid][1])
                    poly.append([pe, pn])
            if len(poly) >= 4:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                xmin, xmax = max(-360.0, min(xs)), min(360.0, max(xs))
                ymin, ymax = max(-360.0, min(ys)), min(360.0, max(ys))
                added = 0
                for _ in range(600):
                    if added >= 220:
                        break
                    pe = rng.uniform(xmin, xmax)
                    pn = rng.uniform(ymin, ymax)
                    if 5.0 <= math.hypot(pe, pn) <= 360.0 and _point_in_xy_ring(pe, pn, poly):
                        ph = rng.uniform(16.0, 46.0)
                        tree_pts.extend([round(pe, 1), round(pn, 1), round(ph, 1)])
                        update_hz(pe, pn, ph, is_bldg=False)
                        added += 1

    buildings_out.sort(key=lambda b: b["el_max_deg"], reverse=True)

    return {
        "site": {
            "name": site_name,
            "lat": round(float(lat_deg), 6),
            "lon": round(float(lon_deg), 6),
            "z_ground_ft": round(float(ground_elev_ft), 2),
            "default_ant_agl_ft": float(ant_agl_ft),
            "freq_hz": float(freq_hz),
            "source": "osm",
        },
        "buildings": buildings_out,
        "trees_ext": tree_pts[: 18000 * 3],
        "terrain": {
            "half_extent_ft": 360.0,
            "grid_n": int(grid_n),
            "z_rel_ft": [0.0] * (grid_n * grid_n),
        },
        "horizon": {
            "az_deg": list(range(360)),
            "bldg_el": [round(v, 1) for v in bldg_el_hz],
            "bldg_f1": [round(v, 1) for v in bldg_f1_hz],
            "all_el": [round(v, 1) for v in all_el_hz],
            "all_f1": [round(v, 1) for v in all_f1_hz],
        },
    }


def fetch_osm_site(lat_deg: float, lon_deg: float, out_site_json: str, site_name: str,
                   ant_agl_ft: float = 10.0, ground_elev_ft: float = 0.0,
                   freq_hz: float = 137.9e6, radius_ft: float = 380.0,
                   anonymize: bool = False) -> dict:
    """Query OpenStreetMap Overpass API worldwide and save site_3d.json."""
    radius_m = int(math.ceil((radius_ft + 100.0) / M2FT))
    query = (
        f"[out:json][timeout:25];"
        f"("
        f'way["building"](around:{radius_m},{lat_deg:.6f},{lon_deg:.6f});'
        f'node["natural"="tree"](around:{radius_m},{lat_deg:.6f},{lon_deg:.6f});'
        f'way["natural"="tree_row"](around:{radius_m},{lat_deg:.6f},{lon_deg:.6f});'
        f'way["natural"="wood"](around:{radius_m},{lat_deg:.6f},{lon_deg:.6f});'
        f'way["landuse"="forest"](around:{radius_m},{lat_deg:.6f},{lon_deg:.6f});'
        f");"
        f"(._;>;);"
        f"out body;"
    )
    body = urllib.parse.urlencode({"data": query}).encode("utf-8")
    ctx = build_ssl_context()
    last_exc = None
    data = None
    for url in OVERPASS_URLS:
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            last_exc = exc
            continue
    if data is None:
        raise RuntimeError(f"OpenStreetMap Overpass query failed on all mirrors: {last_exc}")

    payload = build_osm_site_payload(
        data,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        site_name=site_name,
        ant_agl_ft=ant_agl_ft,
        ground_elev_ft=ground_elev_ft,
        freq_hz=freq_hz,
        anonymize=anonymize,
        radius_ft=radius_ft,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_site_json)), exist_ok=True)
    with open(out_site_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(
        f"Saved OSM site {out_site_json} ({os.path.getsize(out_site_json):,} bytes): "
        f"{len(payload['buildings'])} bldgs, {len(payload['trees_ext']) // 3} tree pts"
    )
    return payload


def main():
    ap = argparse.ArgumentParser(description="Fetch 3D building & tree site data (OpenStreetMap worldwide or USGS 3DEP + FEMA US).")
    ap.add_argument("--lat", type=float, required=True, help="Site latitude (deg, WGS84)")
    ap.add_argument("--lon", type=float, required=True, help="Site longitude (deg, WGS84)")
    ap.add_argument("--radius-ft", type=float, default=500.0, help="Fetch radius around site (ft)")
    ap.add_argument("--osm", action="store_true", help="Fetch worldwide OpenStreetMap buildings & trees and build site_3d.json directly")
    ap.add_argument("--out-site", default="sites/osm_site/site_3d.json", help="Output site_3d.json path (for --osm)")
    ap.add_argument("--site-name", default="OSM Station", help="Display name (for --osm)")
    ap.add_argument("--ant-agl", type=float, default=10.0, help="Antenna height AGL in ft (for --osm)")
    ap.add_argument("--ground-elev-ft", type=float, default=0.0, help="Ground elevation in ft (for --osm)")
    ap.add_argument("--anonymize", action="store_true", help="Replace building labels with Building #N (for --osm)")
    ap.add_argument("--dataset", default=None, help="Explicit USGS EPT dataset name (skips index lookup)")
    ap.add_argument("--out-dir", default="local/site_raw", help="Output directory (for USGS/FEMA mode)")
    ap.add_argument("--max-depth", type=int, default=None, help="Optional max EPT octree depth")
    ap.add_argument("--max-nodes", type=int, default=120, help="Safety cap on downloaded .laz nodes")
    ap.add_argument("--fema-only", action="store_true", help="Only fetch FEMA building footprints")
    ap.add_argument("--list-datasets", action="store_true", help="Only list matching USGS EPT datasets")
    args = ap.parse_args()

    if args.osm:
        fetch_osm_site(
            lat_deg=args.lat,
            lon_deg=args.lon,
            out_site_json=args.out_site,
            site_name=args.site_name,
            ant_agl_ft=args.ant_agl,
            ground_elev_ft=args.ground_elev_ft,
            radius_ft=min(args.radius_ft, 450.0),
            anonymize=args.anonymize,
        )
        return

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.list_datasets:
        matches = find_ept_datasets(args.lat, args.lon)
        for name, count, url in matches:
            print(f"  {name:45s} pts={count:>14,}  {url}")
        return

    fema_json = os.path.join(out_dir, "fema_structures.json")
    fetch_fema_buildings(args.lat, args.lon, args.radius_ft, fema_json)
    if args.fema_only:
        return

    dataset = args.dataset
    if not dataset:
        matches = find_ept_datasets(args.lat, args.lon)
        if not matches:
            raise RuntimeError(f"No USGS 3DEP EPT dataset found covering ({args.lat}, {args.lon}).")
        print(f"Found {len(matches)} matching EPT dataset(s); top candidates:")
        for name, count, _ in matches[:5]:
            print(f"  - {name} ({count:,} pts)")
        dataset = matches[0][0]

    ept_dir = os.path.join(out_dir, "ept_nodes")
    fetch_ept_nodes(
        dataset_name=dataset,
        lat_deg=args.lat,
        lon_deg=args.lon,
        radius_ft=args.radius_ft,
        out_ept_dir=ept_dir,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
    )


if __name__ == "__main__":
    main()
