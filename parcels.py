"""Assign building footprints to parcels and label main and accessory buildings (Phase 1)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

#Parcel use descriptions where the buildings may belong to people who don't own the parcel
#(homes on leased land, mobile home parks). Main vs accessory may not apply to these parcels.
SHARED_LAND_USES = ["RESIDENCE ON LEASED LAND", "MOBILE HOME ON RENTED LAND", "MOBILE HOME PARKS"]

#Parcel attributes copied onto each building
PARCEL_COLS = ["USE_CD_CLPRI", "USE_CD_LITPRI", "USE_CD_LIT2ND", "DWELLING_UNITS", "IMPR_SQ_FT", "ACREAGE", "YR_BUILT"]


def dissolve_parcels(parcels, id_col="PRCL_ID"):
    """Return one polygon per parcel.

    Some parcels are stored as several polygons with the same ID. Their polygons are merged,
    and the attributes are taken from the first row (they're the same in every row).
    """
    dup = parcels[id_col].duplicated(keep=False)
    merged = parcels.loc[dup, [id_col, "geometry"]].dissolve(by=id_col)
    attrs = parcels.loc[dup].drop(columns="geometry").drop_duplicates(id_col).set_index(id_col)
    merged = gpd.GeoDataFrame(attrs.join(merged), geometry="geometry", crs=parcels.crs).reset_index()
    return pd.concat([parcels.loc[~dup], merged], ignore_index=True)


def assign_footprints_to_parcels(footprints, parcels, id_col="PRCL_ID", inside_share=0.9, min_overlap_m2=1.0):
    """Assign each footprint to the parcel it overlaps most.

    Parameters
    ----------
    footprints : GeoDataFrame
        Building footprints. The result keeps their index.
    parcels : GeoDataFrame
        One polygon per parcel (see dissolve_parcels).
    inside_share : float
        A footprint with at least this share of its area in its parcel is "inside parcel";
        with less, it "crosses parcel line".
    min_overlap_m2 : float
        Overlaps smaller than this are ignored when counting how many parcels a footprint touches,
        so that tiny slivers from tracing error along a shared line don't count.

    Returns
    -------
    DataFrame indexed like footprints with: id_col (None if outside every parcel), fp_area_m2,
    share_in_parcel (share of the footprint in its assigned parcel), n_parcels (parcels touched)
    and location ("inside parcel", "crosses parcel line" or "outside any parcel").
    """
    fp = gpd.GeoDataFrame({"fp_area_m2": footprints.area}, geometry=footprints.geometry.to_crs(parcels.crs))
    pairs = gpd.sjoin(fp, parcels[[id_col, "geometry"]], predicate="intersects")
    parcel_geoms = gpd.GeoSeries(parcels.geometry.loc[pairs["index_right"]].values, index=pairs.index, crs=parcels.crs)
    pairs["overlap_m2"] = pairs.geometry.intersection(parcel_geoms).area
    pairs = pairs.drop(columns=["geometry", "index_right"])

    n_parcels = pairs[pairs["overlap_m2"] >= min_overlap_m2].groupby(level=0).size()
    best = pairs.sort_values("overlap_m2", ascending=False)
    best = best[~best.index.duplicated()]

    out = fp.drop(columns="geometry").join(best[[id_col, "overlap_m2"]])
    out["share_in_parcel"] = (out["overlap_m2"] / out["fp_area_m2"]).clip(upper=1)
    out["n_parcels"] = n_parcels.reindex(out.index).fillna(0).astype(int)
    out["location"] = np.select(
        [out[id_col].isna(), out["share_in_parcel"] >= inside_share],
        ["outside any parcel", "inside parcel"], default="crosses parcel line")
    return pd.DataFrame(out.drop(columns="overlap_m2"))


def measure_crossing(footprints, parcels, assigned, id_col="PRCL_ID", step_m=0.5):
    """Measure the part of each footprint that lies outside its assigned parcel.

    Used to judge why footprints cross parcel lines. A thin strip outside the parcel (under ~1 m past the line)
    fits a roof overhang or tracing error; a few meters fits the two maps being offset; a large share
    of the building's width fits a building that really spans parcels.

    Parameters
    ----------
    footprints : GeoDataFrame
        The footprints passed to assign_footprints_to_parcels (same index).
    parcels : GeoDataFrame
        One polygon per parcel, with id_col.
    assigned : DataFrame
        Rows of assign_footprints_to_parcels output to measure (e.g. a sample of crossing footprints).
    step_m : float
        The outside part's edges are split into points this far apart before finding its farthest point.

    Returns
    -------
    DataFrame indexed like assigned with: outside_m2 (area outside the assigned parcel),
    past_line_m (how far the outside part reaches past the parcel line, i.e. the distance from its farthest
    point to the parcel), width_m (the building's narrow side, from its minimum rotated rectangle)
    and past_line_share (past_line_m / width_m).
    """
    fp = footprints.geometry.loc[assigned.index].to_crs(parcels.crs).values
    parcel_geoms = parcels.set_index(id_col).geometry.loc[assigned[id_col]].values
    outside = shapely.difference(fp, parcel_geoms)

    #Farthest point of the outside part from the parcel
    coords, idx = shapely.get_coordinates(shapely.segmentize(outside, step_m), return_index=True)
    dist = shapely.distance(shapely.points(coords), parcel_geoms[idx])
    past_line = pd.Series(dist).groupby(idx).max().reindex(range(len(fp)), fill_value=0.0).to_numpy()

    #Narrow side of the minimum rotated rectangle (5 points per rectangle, first and last the same)
    corners = shapely.get_coordinates(shapely.minimum_rotated_rectangle(fp)).reshape(-1, 5, 2)
    sides = np.hypot(*np.diff(corners[:, :3], axis=1).transpose(2, 0, 1))
    width = sides.min(axis=1)

    return pd.DataFrame({"outside_m2": shapely.area(outside), "past_line_m": past_line, "width_m": width,
                         "past_line_share": past_line / width}, index=assigned.index)


def label_main_and_accessory(assigned, parcel_attrs, id_col="PRCL_ID", multi_main_share=0.5):
    """Label each building as the main building on its parcel or an accessory structure.

    The largest footprint on a parcel is the main building and the others are accessory structures.
    On multifamily parcels (use class MFR or 2+ dwelling units), any building at least
    multi_main_share times the size of the largest is also a main building, because these parcels
    often have several buildings of similar size with one year built.

    Main buildings get the parcel's year built. Accessory structures stay undated (bracketed later).

    Parameters
    ----------
    assigned : DataFrame
        Output of assign_footprints_to_parcels.
    parcel_attrs : DataFrame
        One row per parcel with id_col and the columns in PARCEL_COLS.

    Returns
    -------
    assigned with the parcel columns added and: area_rank (1 = largest on the parcel),
    share_of_largest, role ("main", "main (multifamily)", "accessory" or "no parcel"),
    year_built (main buildings only), multifamily, shared_land and second_unit flags.
    """
    df = assigned.join(parcel_attrs.set_index(id_col)[PARCEL_COLS], on=id_col)

    by_parcel = df.groupby(id_col)["fp_area_m2"]
    df["area_rank"] = by_parcel.rank(ascending=False, method="first")
    df["share_of_largest"] = df["fp_area_m2"] / by_parcel.transform("max")

    df["multifamily"] = (df["USE_CD_CLPRI"] == "MFR") | (df["DWELLING_UNITS"] >= 2)
    df["shared_land"] = df["USE_CD_LITPRI"].str.strip().isin(SHARED_LAND_USES)
    #Secondary use "SECONDARY RESIDENCE ("GRANNY FLAT")": the parcel has a second dwelling (ADU)
    df["second_unit"] = df["USE_CD_LIT2ND"].str.contains("GRANNY", na=False)

    df["role"] = np.select(
        [df[id_col].isna(),
         df["area_rank"] == 1,
         df["multifamily"] & (df["share_of_largest"] >= multi_main_share)],
        ["no parcel", "main", "main (multifamily)"], default="accessory")
    df["year_built"] = df["YR_BUILT"].where(df["role"].str.startswith("main"))
    return df


def _shift(geoms, offsets):
    """Move each geometry by its own (dx, dy) offset."""
    coords, idx = shapely.get_coordinates(geoms, return_index=True)
    return shapely.set_coordinates(geoms.copy(), coords + offsets[idx])


def _best_overlap(fp_geoms, offsets, pair_fp, pair_parcels):
    """Area of each shifted footprint inside the parcel it overlaps most."""
    moved = _shift(fp_geoms, offsets)
    overlap = shapely.area(shapely.intersection(moved[pair_fp], pair_parcels))
    best = np.zeros(len(fp_geoms))
    np.maximum.at(best, pair_fp, overlap)
    return best


def _fit_shifts(fp_geoms, fp_area, key_sets, pair_fp, pair_parcels, max_shift_m, step_m, fine_step_m):
    """Find, for each key, the (dx, dy) that minimizes the footprint area outside the best-matching parcel.

    key_sets is a list of (keys, n_keys). Within one set each footprint has one key (a group, or a group's half),
    so every key in a set is fitted in the same pass. A coarse grid of shifts is searched once for all sets,
    then a fine grid around each key's best coarse shift (one pass per set). Returns one (n_keys, 2) array per set.
    """
    n = len(fp_geoms)
    outside = lambda offsets: fp_area - _best_overlap(fp_geoms, offsets, pair_fp, pair_parcels)
    by_key = lambda values, keys, n_keys: np.bincount(keys, weights=values, minlength=n_keys)

    grid = np.arange(-max_shift_m, max_shift_m + step_m / 2, step_m)
    coarse = np.array([(x, y) for x in grid for y in grid])
    coarse_costs = [[] for _ in key_sets]
    for s in coarse:
        out = outside(np.tile(s, (n, 1)))
        for costs, (keys, n_keys) in zip(coarse_costs, key_sets):
            costs.append(by_key(out, keys, n_keys))

    fine = np.arange(-step_m / 2, step_m / 2 + fine_step_m / 2, fine_step_m)
    fine = np.array([(x, y) for x in fine for y in fine])
    shifts = []
    for costs, (keys, n_keys) in zip(coarse_costs, key_sets):
        best = coarse[np.array(costs).argmin(axis=0)]
        fine_costs = np.array([by_key(outside(best[keys] + s), keys, n_keys) for s in fine])
        shifts.append(best + fine[fine_costs.argmin(axis=0)])
    return shifts


def estimate_offsets(footprints, parcels, assigned, groups, id_col="PRCL_ID", max_shift_m=6.0, step_m=1.5,
                     fine_step_m=0.25, inside_share=0.9, min_footprints=20, seed=0):
    """Estimate how far footprints and parcel lines are offset from each other in each group of parcels, and test it.

    For each group (e.g. an assessor map page), find the shift (dx, dy) of the footprints that puts the least
    footprint area outside the parcels. If the two maps are offset by a consistent amount within a group,
    this shift should remove most crossings. To check that the shift is a real offset and not overfitting,
    the group's footprints are split at random into two halves: the shift is fitted on each half and
    tested on the other half.

    Only footprints within max_shift_m of their parcel's boundary are used, because footprints farther
    inside stay inside under every shift and don't affect the fit. Takes a few minutes for a county.

    Parameters
    ----------
    footprints : GeoDataFrame
        The footprints passed to assign_footprints_to_parcels (same index).
    parcels : GeoDataFrame
        One polygon per parcel, with id_col.
    assigned : DataFrame
        Output of assign_footprints_to_parcels.
    groups : Series
        Group label of each footprint, indexed like assigned (e.g. the map page of its assigned parcel).
    max_shift_m, step_m, fine_step_m : float
        Shifts are searched from -max_shift_m to +max_shift_m in x and y, first every step_m,
        then every fine_step_m within half a coarse step of the best coarse shift.
    inside_share : float
        Same as in assign_footprints_to_parcels: below this share in its best parcel, a footprint crosses a line.
    min_footprints : int
        Groups with fewer footprints near a boundary are not fitted.

    Returns
    -------
    by_group : DataFrame, one row per fitted group, with n_footprints, dx_m, dy_m and shift_m (fitted on all its
        footprints), the shifts fitted on each half (dx_a_m, dy_a_m, dx_b_m, dy_b_m), half_difference_m (distance
        between the two halves' shifts) and the held-out test: crossing_before and crossing_after (footprints that
        cross a line with no shift and with the other half's shift) and outside_m2_before and outside_m2_after.
    by_footprint : DataFrame indexed like the fitted footprints, with group, half ("a"/"b"), and the share of the
        footprint in its best parcel with no shift (share_before), with the other half's shift (share_heldout)
        and with the group's full shift (share_full).
    """
    df = assigned[assigned[id_col].notna()].copy()
    df["group"] = groups.reindex(df.index)
    df = df[df["group"].notna()]

    fp_geoms = footprints.geometry.loc[df.index].to_crs(parcels.crs).values
    own = parcels.set_index(id_col).geometry.loc[df[id_col]].values
    near = ~shapely.within(shapely.buffer(fp_geoms, max_shift_m), own)
    df, fp_geoms = df[near], fp_geoms[near]

    counts = df["group"].value_counts()
    keep = df["group"].isin(counts[counts >= min_footprints].index).to_numpy()
    df, fp_geoms = df[keep], fp_geoms[keep]
    fp_area = shapely.area(fp_geoms)

    #Candidate parcels: any parcel a footprint could overlap after the largest shift, clipped to that reach
    #(clipping makes the repeated intersections faster)
    reach = shapely.buffer(fp_geoms, max_shift_m + step_m)
    cand = gpd.sjoin(gpd.GeoDataFrame(geometry=reach, crs=parcels.crs), parcels[[id_col, "geometry"]], predicate="intersects")
    pair_fp = cand.index.to_numpy()
    pair_parcels = shapely.intersection(parcels.geometry.loc[cand["index_right"]].values, reach[pair_fp])

    group_names = np.array(sorted(df["group"].unique()))
    g = np.searchsorted(group_names, df["group"].to_numpy())
    half = np.random.default_rng(seed).integers(0, 2, len(df))
    n = len(group_names)

    shift_halves, shift_all = _fit_shifts(
        fp_geoms, fp_area, [(g * 2 + half, n * 2), (g, n)], pair_fp, pair_parcels,
        max_shift_m=max_shift_m, step_m=step_m, fine_step_m=fine_step_m)
    shift_a, shift_b = shift_halves[0::2], shift_halves[1::2]

    zero = np.zeros((len(df), 2))
    heldout = np.where((half == 0)[:, None], shift_b[g], shift_a[g])
    share = lambda offsets: _best_overlap(fp_geoms, offsets, pair_fp, pair_parcels) / fp_area
    by_footprint = pd.DataFrame({
        "group": df["group"].to_numpy(), "half": np.where(half == 0, "a", "b"),
        "share_before": share(zero), "share_heldout": share(heldout), "share_full": share(shift_all[g]),
    }, index=df.index)

    out_before = fp_area * (1 - by_footprint["share_before"])
    out_after = fp_area * (1 - by_footprint["share_heldout"])
    by_group = pd.DataFrame({
        "n_footprints": np.bincount(g, minlength=n),
        "dx_m": shift_all[:, 0], "dy_m": shift_all[:, 1], "shift_m": np.hypot(*shift_all.T),
        "dx_a_m": shift_a[:, 0], "dy_a_m": shift_a[:, 1], "dx_b_m": shift_b[:, 0], "dy_b_m": shift_b[:, 1],
        "half_difference_m": np.hypot(*(shift_a - shift_b).T),
        "crossing_before": np.bincount(g, weights=by_footprint["share_before"] < inside_share, minlength=n),
        "crossing_after": np.bincount(g, weights=by_footprint["share_heldout"] < inside_share, minlength=n),
        "outside_m2_before": np.bincount(g, weights=out_before, minlength=n),
        "outside_m2_after": np.bincount(g, weights=out_after, minlength=n),
    }, index=pd.Index(group_names, name="group"))
    return by_group, by_footprint
