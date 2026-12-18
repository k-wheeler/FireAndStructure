"""Build a structure graph (buildings and the distances between them) for any county.

The output follows the Vibrant Planet (VP) California structure graph used for El Dorado
(``ca_vpdc_nodes.parquet`` and ``ca_vpdc_edges_0_10.parquet``):

- nodes: one row per building, with ``objectid``, ``degree_10`` (number of buildings within 10 m),
  ``min_ssd`` (wall-to-wall distance to the nearest building, searched out to 100 m) and the footprint.
- edges: one row per pair of buildings closer than 10 m, each pair once, with ``objectid1``,
  ``objectid2``, ``distance`` and ``wkt_edge`` (the shortest line between the two footprints).

Footprints come from CarbonPlan's Open Climate Risk buildings (Overture Maps footprints with
building-level wildfire risk), read one county at a time from Source Coop.

Checked against VP for El Dorado (VP's own footprints, EPSG:3310): every VP edge is reproduced, with the
same distances, and ``degree_10`` and ``min_ssd`` match for all but 14 of 99,785 buildings. Those 14 are
within 56 m of the county line, where VP (built statewide) found a closer neighbor in the next county. To
avoid that edge effect, pass the buildings just outside the area as ``context`` to build_structure_graph.

Differences from VP:
- Touching or overlapping footprints are kept as edges with distance 0 (VP's edges file leaves them out).
- A building with no other building within the search distance gets ``min_ssd`` = NaN.
"""

import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import shapely

FT_TO_M = 0.3048
# Hedayati et al. (2026) cutoffs
HARDENING_CUTOFF = 20 * FT_TO_M         # < 20 ft: unlikely to survive
LIKELY_SURVIVAL_CUTOFF = 30 * FT_TO_M   # >= 30 ft: likely to survive

CARBONPLAN_BUCKET = "us-west-2.opendata.source.coop"
CARBONPLAN_BUILDINGS = ("carbonplan/carbonplan-ocr/output/fire-risk/vector/production/{version}"
                        "/geoparquet/buildings.parquet")


def building_ids(geometry):
    """A stable ID for each footprint: the first 16 hex digits of the SHA-1 of its WKB.

    The same footprint gets the same ID every time, whatever order the rows come in. Identical
    footprints (exact duplicates) get the same ID.
    """
    return pd.Series([hashlib.sha1(w).hexdigest()[:16] for w in shapely.to_wkb(np.asarray(geometry))],
                     index=getattr(geometry, "index", None))


def download_carbonplan_buildings(state_fips, county_fips, out_path, version="v1.1.0", overwrite=False):
    """Download one county's buildings from CarbonPlan's Open Climate Risk dataset and save them.

    state_fips, county_fips: e.g. "41", "017" (Deschutes County, OR).
    out_path: GeoParquet file to write. If it already exists it is read instead of downloading again
        (pass overwrite=True to download again).
    The files are public on Source Coop (anonymous S3 access). Footprints are Overture Maps buildings,
    in EPSG:4326, with CarbonPlan's building-level risk columns (rps_*, bp_*, crps_scott). GEOID is the
    census block, not a building ID, so `objectid` (see building_ids) is added. Exact duplicate
    footprints are dropped.
    Returns the GeoDataFrame.
    """
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        return gpd.read_parquet(out_path)

    s3 = pafs.S3FileSystem(anonymous=True, region="us-west-2")
    folder = (f"{CARBONPLAN_BUCKET}/{CARBONPLAN_BUILDINGS.format(version=version)}"
              f"/state_fips={state_fips}/county_fips={county_fips}")
    files = sorted(i.path for i in s3.get_file_info(pafs.FileSelector(folder, recursive=True))
                   if i.type == pafs.FileType.File and i.path.endswith(".parquet"))
    if not files:
        raise FileNotFoundError(f"No files under s3://{folder}")
    tables = [pq.read_table(f, filesystem=s3) for f in files]
    table = pa.concat_tables([t for t in tables if t.num_rows], promote_options="default")

    df = table.drop_columns([c for c in ["bbox"] if c in table.column_names]).to_pandas()
    gdf = gpd.GeoDataFrame(df.drop(columns="geometry"), geometry=gpd.GeoSeries.from_wkb(df["geometry"]), crs="EPSG:4326")
    gdf["state_fips"], gdf["county_fips"] = state_fips, county_fips
    gdf.insert(0, "objectid", building_ids(gdf.geometry).to_numpy())
    n = len(gdf)
    gdf = gdf.drop_duplicates("objectid").reset_index(drop=True)
    print(f"{n:,} buildings read from {len(files)} files; {n - len(gdf):,} exact duplicate footprints dropped")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(out_path)
    return gdf


def building_pairs(geoms, max_distance_m, chunk=20_000):
    """All pairs of footprints within max_distance_m of each other, each pair once.

    geoms: array of shapely geometries in a projected CRS with meters.
    Returns (i, j, distance) arrays, positions into geoms with i < j, and the wall-to-wall distance
    (0 for touching or overlapping footprints). Done in chunks to limit memory in dense areas.
    """
    geoms = np.asarray(geoms)
    tree = shapely.STRtree(geoms)
    out_i, out_j, out_d = [], [], []
    for start in range(0, len(geoms), chunk):
        i, j = tree.query(geoms[start:start + chunk], predicate="dwithin", distance=max_distance_m)
        i = i + start
        keep = i < j
        i, j = i[keep], j[keep]
        out_i.append(i); out_j.append(j); out_d.append(shapely.distance(geoms[i], geoms[j]))
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_d)


def build_structure_graph(footprints, crs, id_col="objectid", edge_max_m=10.0, search_m=100.0,
                          cutoffs=(HARDENING_CUTOFF, LIKELY_SURVIVAL_CUTOFF), edge_lines=True, context=None):
    """Nodes and edges of the structure graph, in the layout of the VP California dataset.

    footprints: GeoDataFrame of building polygons with an ID column.
    crs: projected CRS (meters) to measure distances in. Use one with little scale error over the area,
        e.g. the UTM zone (EPSG:26910 for western Oregon and Deschutes County) or a state's own Albers
        (EPSG:3310 for California, which VP used).
    edge_max_m: pairs closer than this are kept as edges (VP: 10 m).
    search_m: how far to look for each building's nearest neighbor (VP: 100 m).
    cutoffs: the Hedayati et al. (2026) cutoffs, for the neighbor counts.
    context: optional GeoDataFrame of buildings just outside the area (e.g. within search_m of a county
        line, from the neighboring counties). They count as neighbors but get no row in nodes; edges to
        them are kept, so an edge's objectid may not be in nodes.

    Returns (nodes, edges):
      nodes: GeoDataFrame in `crs` with id_col, degree_10 (buildings within edge_max_m), min_ssd (distance
        to the nearest building, NaN if none within search_m), n_under_20ft and n_20_30ft (neighbors in
        each Hedayati class), dist_class (class of the nearest neighbor: "< 20 ft", "20-30 ft" or
        ">= 30 ft") and the footprint geometry, plus the input's other columns.
      edges: DataFrame with objectid1 < objectid2, distance (m) and, if edge_lines, wkt_edge.
    """
    nodes = footprints.to_crs(crs).reset_index(drop=True)
    n = len(nodes)
    allb = nodes[[id_col, "geometry"]]
    if context is not None:
        ctx = context.to_crs(crs)
        ctx = ctx.loc[~ctx[id_col].isin(nodes[id_col]), [id_col, "geometry"]]
        allb = pd.concat([allb, ctx], ignore_index=True)
    geoms = allb.geometry.to_numpy()
    i, j, d = building_pairs(geoms, search_m)
    # Only pairs with at least one building in the area (i < j, and the area's buildings come first)
    keep = i < n
    i, j, d = i[keep], j[keep], d[keep]

    both = np.concatenate([i, j])
    dist = np.concatenate([d, d])
    in_area = both < n
    both, dist = both[in_area], dist[in_area]
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, both, dist)
    nodes["degree_10"] = np.bincount(both[dist < edge_max_m], minlength=n)
    nodes["min_ssd"] = np.where(np.isfinite(nearest), nearest, np.nan)
    nodes["n_under_20ft"] = np.bincount(both[dist < cutoffs[0]], minlength=n)
    nodes["n_20_30ft"] = np.bincount(both[(dist >= cutoffs[0]) & (dist < cutoffs[1])], minlength=n)
    nodes["dist_class"] = np.select([nearest < cutoffs[0], nearest < cutoffs[1]], ["< 20 ft", "20-30 ft"], default=">= 30 ft")

    close = d < edge_max_m
    ids = allb[id_col].to_numpy()
    a, b = ids[i[close]], ids[j[close]]
    swap = a > b
    edges = pd.DataFrame({"objectid1": np.where(swap, b, a), "objectid2": np.where(swap, a, b), "distance": d[close]})
    if edge_lines:
        edges["wkt_edge"] = shapely.to_wkt(shapely.shortest_line(geoms[i[close]], geoms[j[close]]))
    edges = edges.sort_values(["objectid1", "objectid2"]).reset_index(drop=True)

    cols = [id_col, "degree_10", "min_ssd", "n_under_20ft", "n_20_30ft", "dist_class"]
    nodes = nodes[cols + [c for c in nodes.columns if c not in cols]]
    return nodes, edges


def edges_as_labels(nodes, edges, id_col="objectid"):
    """Edges as index labels of `nodes` (columns i < j, distance_m), the form temporal_density.py uses."""
    label = pd.Series(nodes.index, index=nodes[id_col].to_numpy())
    keep = edges["objectid1"].isin(label.index) & edges["objectid2"].isin(label.index)
    e = edges[keep]
    ij = np.sort(np.column_stack([label.loc[e["objectid1"]].to_numpy(), label.loc[e["objectid2"]].to_numpy()]), axis=1)
    return pd.DataFrame({"i": ij[:, 0], "j": ij[:, 1], "distance_m": e["distance"].to_numpy()})
