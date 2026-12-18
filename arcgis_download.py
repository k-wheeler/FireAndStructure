"""Download features from a public ArcGIS REST layer (FeatureServer/MapServer), keeping only those that
intersect an area of interest, and cache the result as a GeoPackage."""

import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

DEFAULT_CRS = "EPSG:3310"  # NAD83 / California Albers, the structure graph's CRS


def _get(url, params, retries=4, timeout=120):
    """Request a JSON response, retrying a few times on network errors or ArcGIS error messages.

    Queries are sent as POST because long lists of object IDs make the URL too long for a GET.
    """
    for attempt in range(retries):
        try:
            if url.endswith("/query"):
                r = requests.post(url, data=params, timeout=timeout)
            else:
                r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(data["error"])
            return data
        except (requests.RequestException, RuntimeError, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def _fetch_esri_json(layer_url, ids, out_fields="*"):
    """Fetch features as Esri JSON in EPSG:4326.

    Used for features the server fails to return as GeoJSON. Polygons only: clockwise
    rings are outer rings and counterclockwise rings are holes, as in the Esri JSON format.
    Returns a GeoDataFrame in EPSG:4326, or None if the server fails this way too.
    """
    import shapely

    try:
        data = _get(f"{layer_url}/query", {"objectIds": ",".join(map(str, ids)), "outFields": out_fields,
                                           "returnGeometry": "true", "outSR": 4326, "f": "json"}, retries=2)
    except (requests.RequestException, RuntimeError, ValueError):
        return None
    sr = data.get("spatialReference", {})
    crs = sr.get("latestWkid") or sr.get("wkid")
    rows, geoms = [], []
    for f in data.get("features", []):
        polys = []
        for ring in (f.get("geometry") or {}).get("rings", []):
            ring = shapely.LinearRing(ring)
            if not ring.is_ccw:
                polys.append([ring, []])
            elif polys:
                polys[-1][1].append(ring)
        geom = shapely.MultiPolygon([shapely.Polygon(shell, holes) for shell, holes in polys]) if polys else None
        rows.append(f["attributes"])
        geoms.append(shapely.make_valid(geom) if geom is not None else None)
    if not rows:
        return None
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=crs).to_crs(4326)


def download_layer(layer_url, out_path, area=None, where="1=1", crs=DEFAULT_CRS, chunk=500, overwrite=False, out_fields="*"):
    """Download a layer's features that intersect `area` and save them to `out_path` (GeoPackage).

    layer_url: URL of one layer, e.g. ".../FeatureServer/0".
    area: GeoDataFrame/GeoSeries of the area of interest (e.g. one county). The server is queried with its
        bounding box, then features are kept only if they intersect the area itself. None keeps everything.
    where: SQL filter applied on the server.
    out_fields: comma-separated fields to keep (default all), e.g. to leave out owner names.
    Returns the GeoDataFrame. If out_path already exists it is read instead of downloading again
    (delete the file, or pass overwrite=True, to download again).
    """
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        return gpd.read_file(out_path)

    meta = _get(layer_url, {"f": "json"})
    oid_field = meta.get("objectIdField") or next(f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeOID")
    date_fields = [f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeDate"]

    query = {"where": where, "f": "json"}
    if area is not None:
        xmin, ymin, xmax, ymax = area.to_crs(4326).total_bounds
        query |= {
            "geometry": f"{xmin},{ymin},{xmax},{ymax}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
        }

    # Fetch the object IDs first, then the features in chunks of IDs. This is more reliable than
    # paging with offsets, which some services do not support or return in an unstable order.
    ids = sorted(_get(f"{layer_url}/query", query | {"returnIdsOnly": "true"}).get("objectIds") or [])
    print(f"{len(ids):,} features to download from {layer_url}")

    parts, failed = [], []

    def fetch(batch):
        # Some servers fail to return some features as GeoJSON (Deschutes County's tax lots: most lots
        # above OBJECTID ~80,000) but return them as Esri JSON. A batch that fails as GeoJSON is fetched
        # as Esri JSON; if that fails too, it is split in half until the failing features are found.
        params = {"objectIds": ",".join(map(str, batch)), "outFields": out_fields, "returnGeometry": "true",
                  "outSR": 4326, "f": "geojson"}
        try:
            data = _get(f"{layer_url}/query", params, retries=2)
        except (requests.RequestException, RuntimeError, ValueError):
            esri = _fetch_esri_json(layer_url, batch, out_fields)
            if esri is not None:
                parts.append(esri)
            elif len(batch) > 1:
                fetch(batch[:len(batch) // 2])
                fetch(batch[len(batch) // 2:])
            else:
                failed.append(batch[0])
            return
        if data.get("features"):
            parts.append(gpd.GeoDataFrame.from_features(data["features"], crs=4326))

    for i in range(0, len(ids), chunk):
        fetch(ids[i:i + chunk])
        print(f"  {min(i + chunk, len(ids)):,} / {len(ids):,}", end="\r")
    print()
    if failed:
        print(f"{len(failed):,} features could not be downloaded ({oid_field}: {failed[:20]}{' ...' if len(failed) > 20 else ''})")

    if not parts:
        raise RuntimeError(f"No features returned from {layer_url}")
    gdf = pd.concat(parts, ignore_index=True).to_crs(crs)

    # ArcGIS returns dates as milliseconds since 1970
    for col in date_fields:
        if col in gdf.columns:
            gdf[col] = pd.to_datetime(gdf[col], unit="ms", errors="coerce")

    if area is not None:
        area_geom = area.to_crs(crs).union_all()
        gdf = gdf[gdf.intersects(area_geom)].reset_index(drop=True)

    gdf["geometry"] = gdf.geometry.make_valid()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_path, driver="GPKG")
    print(f"Saved {len(gdf):,} features to {out_path}")
    return gdf


def download_table(table_url, out_path, where="1=1", chunk=1000, overwrite=False):
    """Download the rows of a public ArcGIS table (no geometry) and save them to `out_path` (Parquet).

    table_url: URL of one table, e.g. ".../MapServer/6".
    where: SQL filter applied on the server.
    Returns the DataFrame. If out_path already exists it is read instead of downloading again
    (pass overwrite=True to download again).
    """
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        return pd.read_parquet(out_path)

    meta = _get(table_url, {"f": "json"})
    chunk = min(chunk, meta.get("maxRecordCount") or chunk)
    date_fields = [f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeDate"]
    ids = sorted(_get(f"{table_url}/query", {"where": where, "returnIdsOnly": "true", "f": "json"}).get("objectIds") or [])
    print(f"{len(ids):,} rows to download from {table_url}")

    parts = []
    for i in range(0, len(ids), chunk):
        batch = ids[i:i + chunk]
        data = _get(f"{table_url}/query", {"objectIds": ",".join(map(str, batch)), "outFields": "*", "f": "json"})
        parts.append(pd.DataFrame([f["attributes"] for f in data.get("features", [])]))
        print(f"  {min(i + chunk, len(ids)):,} / {len(ids):,}", end="\r")
    print()

    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        raise RuntimeError(f"No rows returned from {table_url}")
    for col in date_fields:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], unit="ms", errors="coerce")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print(f"Saved {len(df):,} rows to {out_path}")
    return df
