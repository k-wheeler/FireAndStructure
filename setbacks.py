"""Building setbacks from parcel lines (county-agnostic).

Used to check fire-safe setback rules such as California's 30 ft setback (14 CCR 1276.01).
All geometries must be in a projected CRS in meters.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

FT = 0.3048  # meters per foot


def shift_footprints(geoms, shifts):
    """Move each footprint by its (dx, dy) in meters; rows of shifts that are NaN mean no shift."""
    shifts = np.nan_to_num(np.asarray(shifts, dtype=float))
    return np.array([shapely.affinity.translate(g, dx, dy) for g, (dx, dy) in zip(geoms, shifts)], dtype=object)


def parcel_setbacks(footprints, parcels):
    """Shortest distance (m) from each footprint to its parcel's boundary; 0 if the footprint isn't inside the parcel.

    footprints, parcels: arrays of shapely geometries, paired row by row. A footprint that crosses its parcel line
    (or has no parcel) gets 0.
    """
    footprints, parcels = np.asarray(footprints, dtype=object), np.asarray(parcels, dtype=object)
    inside = shapely.within(footprints, parcels)
    dist = shapely.distance(footprints, shapely.boundary(parcels))
    return np.where(inside & ~np.isnan(dist), dist, 0.0)


def room_for_setback(footprints, parcels, setback_m):
    """Rough test of whether a footprint's building could have been placed with the full setback on its parcel.

    True if the parcel, shrunk by the setback, still has at least the footprint's area, and shrinking it further by
    half the footprint's shorter side (from its oriented bounding rectangle) leaves something. Both are necessary
    conditions, so False means the setback almost certainly couldn't be met; True means it probably could.
    """
    footprints, parcels = np.asarray(footprints, dtype=object), np.asarray(parcels, dtype=object)
    rect = shapely.oriented_envelope(footprints)
    short = np.array([min(np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1])))
                      for c in (np.asarray(r.exterior.coords) for r in rect)])
    big_enough = shapely.area(shapely.buffer(parcels, -setback_m)) >= shapely.area(footprints)
    wide_enough = ~shapely.is_empty(shapely.buffer(parcels, -(setback_m + short / 2)))
    return big_enough & wide_enough


def frontage_points(points, street_names, roads, road_names, search_m=300):
    """Point on each building's frontage road nearest to it, and the distance to it (m).

    points: GeoSeries of building points (e.g. footprint centroids). street_names: the street name of each building's
    address (e.g. the parcel's ADDR_STR_NAME), or empty/NaN. roads: GeoSeries of road centerlines; road_names: their
    names in the same form. The frontage road is the nearest road whose name matches the address street within
    search_m; if none matches, the nearest road of any name. Returns a DataFrame indexed like points with columns
    road (position in roads), x, y (nearest point on that road), road_distance_m and name_match (bool).
    """
    clean = lambda s: s.fillna("").astype(str).str.strip().str.upper()
    pts = gpd.GeoDataFrame({"street": clean(street_names).to_numpy()}, geometry=points.to_numpy(), crs=points.crs,
                           index=points.index)
    rds = gpd.GeoDataFrame({"road_name": clean(road_names).to_numpy()}, geometry=roads.to_numpy(), crs=roads.crs)

    # Roads with the address's street name, within search_m
    pairs = gpd.sjoin(pts, rds, predicate="dwithin", distance=search_m)
    pairs = pairs[(pairs["street"] != "") & (pairs["street"] == pairs["road_name"])]
    pairs = pairs.reset_index(names="building")
    pairs["dist"] = shapely.distance(pts.geometry.loc[pairs["building"]].to_numpy(),
                                     rds.geometry.loc[pairs["index_right"]].to_numpy())
    best = pairs.sort_values("dist").drop_duplicates("building").set_index("building")
    road_idx = best["index_right"].reindex(pts.index)
    name_match = road_idx.notna()

    # Others: nearest road of any name
    rest = pts[~name_match]
    if len(rest):
        near = gpd.sjoin_nearest(rest, rds, how="left")
        near = near[~near.index.duplicated()]
        road_idx.loc[rest.index] = near["index_right"]
    road_idx = road_idx.astype(int)

    road_geoms = rds.geometry.loc[road_idx.to_numpy()].to_numpy()
    nearest = shapely.shortest_line(pts.geometry.to_numpy(), road_geoms)
    end = shapely.get_point(nearest, 1)
    return pd.DataFrame({"road": road_idx.to_numpy(), "x": shapely.get_x(end), "y": shapely.get_y(end),
                         "road_distance_m": shapely.length(nearest), "name_match": name_match.to_numpy()},
                        index=points.index)


def frontage_direction(footprint, parcel, road, simplify_m=2.0, near_m=5.0):
    """Unit vector from a footprint toward its frontage, at right angles to the parcel's front line.

    road: the frontage road's centerline (shapely geometry; see frontage_points). The parcel outline is simplified
    (tolerance simplify_m) into straight edges, and each edge's mean distance to the road is measured. The front line
    is the longest edge within near_m of the closest edge's mean distance, so a short corner cut doesn't win over the
    real frontage. Its normal, turned to point out of the parcel, is the direction. NaN if the parcel is degenerate.
    """
    if parcel.geom_type == "MultiPolygon":
        parcel = max(parcel.geoms, key=lambda p: p.intersection(footprint).area)
    ring = np.asarray(parcel.exterior.simplify(simplify_m).coords)
    if len(ring) < 4:
        return np.array([np.nan, np.nan])
    a, b = ring[:-1], ring[1:]
    length = np.hypot(*(b - a).T)
    t = np.linspace(0, 1, 5)[:, None, None]
    samples = a[None] + t * (b - a)[None]                       # 5 points along each edge
    dist = shapely.distance(shapely.points(samples.reshape(-1, 2)), road).reshape(5, -1).mean(axis=0)
    ok = (dist <= dist.min() + near_m) & (length > 0)
    k = np.flatnonzero(ok)[np.argmax(length[ok])]
    edge = b[k] - a[k]
    n = np.array([-edge[1], edge[0]]) / length[k]
    mid = (a[k] + b[k]) / 2
    if parcel.contains(shapely.Point(*(mid + n * 0.5))):        # point the normal out of the parcel
        n = -n
    return n


def side_yards(footprint, parcel, toward_road, max_angle_from_depth=50):
    """Signed distances (m) from a footprint to its parcel's left and right side lines, seen from the road.

    toward_road: (dx, dy) vector from the footprint toward its front line (see frontage_direction). The footprint and
    parcel are rotated so that this vector points down; the side lines are then the parts of the parcel boundary
    within the footprint's depth (its y-range) whose segments run within max_angle_from_depth degrees of the
    front-to-back direction. Left gap = footprint's left edge minus the nearest left side line, right gap likewise;
    negative if the footprint crosses that line. A sideways shift between the footprint and parcel maps adds to one
    gap what it takes from the other, so their average doesn't depend on it.
    Returns (left_m, right_m); NaN for a side with no side line found.
    """
    dx, dy = toward_road
    if not np.isfinite(dx) or (dx == 0 and dy == 0):
        return np.nan, np.nan
    center = footprint.centroid
    angle = -90 - np.degrees(np.arctan2(dy, dx))  # rotate the road direction to point down (-y)
    fp = shapely.affinity.rotate(footprint, angle, origin=center)
    par = shapely.affinity.rotate(parcel, angle, origin=center)
    if par.geom_type == "MultiPolygon":  # the part holding the footprint
        par = max(par.geoms, key=lambda p: p.intersection(fp).area)
    x0, y0, x1, y1 = fp.bounds
    cx = (x0 + x1) / 2
    px0, _, px1, _ = par.bounds
    strip = shapely.box(min(px0, x0) - 1, y0, max(px1, x1) + 1, y1)
    pieces = shapely.get_parts(shapely.intersection(par.exterior, strip))
    left, right = [], []
    tan_max = np.tan(np.radians(max_angle_from_depth))
    for piece in pieces:
        if piece.geom_type != "LineString":
            continue
        c = np.asarray(piece.coords)
        for (ax, ay), (bx, by) in zip(c[:-1], c[1:]):
            if abs(bx - ax) > tan_max * abs(by - ay):  # runs too much across: part of the front or back line
                continue
            (left if (ax + bx) / 2 < cx else right).append((ax, bx))
    left_m = x0 - max(max(s) for s in left) if left else np.nan
    right_m = min(min(s) for s in right) - x1 if right else np.nan
    return left_m, right_m


def setback_tiers(setback_ft, edges=(10, 20, 30), labels=("under 10 ft", "10-20 ft", "20-30 ft", "30 ft or more")):
    """Bin setbacks (ft) into tiers: [0, 10), [10, 20), [20, 30), 30 or more by default."""
    return pd.cut(setback_ft, [-np.inf, *edges, np.inf], right=False, labels=list(labels))
