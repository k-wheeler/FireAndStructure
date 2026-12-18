"""Phase 5: classify each new building as infill or expansion.

Two classifications, for the buildings new in a period (first standing after the start year y0 and by the end year y1),
compared with the buildings standing at y0:
- Landscape expansion index (LEI; Liu et al. 2010, adapted to single buildings).
- A parcel-based classification: same-parcel infill, new-parcel infill or expansion.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from temporal_density import CLASSES

LEI_TYPES = ["infill", "edge expansion", "outlying"]
PARCEL_TYPES = ["same-parcel infill", "new-parcel infill", "expansion"]


def _pairs(new, old, max_distance_m):
    """Pairs of (new, existing) buildings within max_distance_m, with their wall-to-wall distance (positions)."""
    tree = shapely.STRtree(old)
    i, j = tree.query(new, predicate="dwithin", distance=max_distance_m)
    return i, j, shapely.distance(new[i], old[j])


def landscape_expansion_index(new, old, pair_i, pair_j, pair_dist, buffer_m):
    """LEI (0-100) of each new building.

    new, old: arrays of footprint geometries (new buildings; buildings standing at the start of the period).
    pair_*: candidate pairs from _pairs, at least buffer_m apart at most.
    Each building's zone is the land within buffer_m / 2 of it. LEI is 100 x the share of the new building's zone
    (outside its own footprint) covered by the zones of existing buildings. It is 0 when no existing building is
    within buffer_m, and close to 100 when the new building is surrounded.
    """
    half = buffer_m / 2
    keep = pair_dist <= buffer_m
    pi, pj = pair_i[keep], pair_j[keep]
    ring = shapely.difference(shapely.buffer(new, half, quad_segs=4), new)
    ring_area = shapely.area(ring)
    pieces = shapely.intersection(ring[pi], shapely.buffer(old[pj], half, quad_segs=4))

    covered = np.zeros(len(new))
    counts = np.bincount(pi, minlength=len(new))
    single = counts[pi] == 1
    covered[pi[single]] = shapely.area(pieces[single])
    multi = ~single
    if multi.any():
        order = np.argsort(pi[multi], kind="stable")
        idx, grp_pieces = pi[multi][order], pieces[multi][order]
        starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
        for s, e in zip(starts, np.r_[starts[1:], len(idx)]):
            covered[idx[s]] = shapely.area(shapely.union_all(grp_pieces[s:e]))
    return 100 * np.divide(covered, ring_area, out=np.zeros(len(new)), where=ring_area > 0)


def lei_type(lei):
    """Infill if LEI > 50, edge expansion if 0 < LEI <= 50, outlying if LEI = 0."""
    return pd.Series(np.select([lei > 50, lei > 0], LEI_TYPES[:2], LEI_TYPES[2]), index=lei.index)


def classify_new_buildings(buildings, footprints, first_year, classes, y0, y1, buffers=(50, 100, 200),
                           near_m=100, id_col="PRCL_ID", exclude=None):
    """Infill/expansion type of each building new between y0 and y1.

    buildings: the Phase 1-3 building table (role, id_col). footprints: GeoSeries of footprint geometry, same index.
    first_year: year each building first stands (one bracket). classes: Phase 4 classes for the same bracket.
    exclude: boolean Series of buildings never counted as new (post-fire replacements).
    Returns one row per new building: role, class entered (class at y1), LEI and LEI type for each buffer,
    distance to the nearest existing building, and the parcel-based type.
    """
    new_sel = (first_year > y0) & (first_year <= y1)
    if exclude is not None:
        new_sel &= ~exclude.reindex(first_year.index, fill_value=False)
    old_sel = classes[y0].isin(CLASSES)
    new_ids, old_ids = first_year.index[new_sel], classes.index[old_sel]
    new = shapely.make_valid(footprints.loc[new_ids].to_numpy())
    old = shapely.make_valid(footprints.loc[old_ids].to_numpy())

    pi, pj, dist = _pairs(new, old, max(max(buffers), near_m))
    out = pd.DataFrame({"role": buildings.loc[new_ids, "role"].to_numpy(),
                        "class_entered": classes.loc[new_ids, y1].to_numpy()}, index=new_ids)
    nearest = np.full(len(new_ids), np.inf)
    np.minimum.at(nearest, pi, dist)
    out["nearest_existing_m"] = nearest
    for b in buffers:
        out[f"lei_{b}"] = landscape_expansion_index(new, old, pi, pj, dist, b)
        out[f"lei_type_{b}"] = lei_type(out[f"lei_{b}"])

    parcels_with_existing = set(buildings.loc[old_ids, id_col].dropna())
    same_parcel = buildings.loc[new_ids, id_col].isin(parcels_with_existing).to_numpy()
    out["parcel_type"] = np.select([same_parcel, nearest <= near_m], PARCEL_TYPES[:2], PARCEL_TYPES[2])
    return out


def counts_and_shares(df, rows, col, order):
    """Table of counts with the row share in parentheses, e.g. '1,234 (56%)'."""
    counts = pd.crosstab([df[r] for r in rows] if isinstance(rows, list) else df[rows], df[col])
    counts = counts.reindex(columns=order, fill_value=0)
    counts["all"] = counts.sum(axis=1)
    share = counts.div(counts["all"], axis=0)
    return counts.map("{:,}".format) + share.map(" ({:.0%})".format)
