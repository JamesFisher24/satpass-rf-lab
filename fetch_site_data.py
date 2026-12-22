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

R_EARTH_3857 = 6378137.0
M2FT = 3.280839895013123
USER_AGENT = "SatPassRFLab/1.0"


def ll_to_3857(lat_deg: float, lon_deg: float):
    x = R_EARTH_3857 * math.radians(lon_deg)
    y = R_EARTH_3857 * math.log(math.tan(math.pi / 4.0 + math.radians(lat_deg) / 2.0))
    return x, y


def _http_get_bytes(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    import time
    last_exc = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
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


def main():
    ap = argparse.ArgumentParser(description="Fetch USGS 3DEP EPT LiDAR and FEMA building footprints for a US site.")
    ap.add_argument("--lat", type=float, required=True, help="Site latitude (deg, WGS84)")
    ap.add_argument("--lon", type=float, required=True, help="Site longitude (deg, WGS84)")
    ap.add_argument("--radius-ft", type=float, default=500.0, help="Fetch radius around site (ft)")
    ap.add_argument("--dataset", default=None, help="Explicit USGS EPT dataset name (skips index lookup)")
    ap.add_argument("--out-dir", default="local/site_raw", help="Output directory")
    ap.add_argument("--max-depth", type=int, default=None, help="Optional max EPT octree depth")
    ap.add_argument("--max-nodes", type=int, default=120, help="Safety cap on downloaded .laz nodes")
    ap.add_argument("--fema-only", action="store_true", help="Only fetch FEMA building footprints")
    ap.add_argument("--list-datasets", action="store_true", help="Only list matching USGS EPT datasets")
    args = ap.parse_args()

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
