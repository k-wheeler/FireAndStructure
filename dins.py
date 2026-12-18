"""Correct building counts for fire losses using CAL FIRE damage inspections (DINS) (Phase 3)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

#DINS records that aren't buildings in the footprint data
EXCLUDED_TYPES = ["Motor Home", "Infrastructure"]

#Role given to destroyed buildings that have no footprint and are added from DINS points
DESTROYED_NO_FOOTPRINT = "destroyed (no footprint)"


def prepare_dins(dins, parcels, id_col="PRCL_ID", min_year=1800):
    """Add fire_year, destroyed, the record's parcel and a usable year built to the DINS records.

    The parcel is the one whose ID matches the record's APN (first 9 digits), or else the parcel the point falls in.
    DINS YEARBUILT is kept only if it's a plausible year before the fire.
    """
    d = dins.to_crs(parcels.crs).copy()
    d["fire_year"] = pd.to_datetime(d["INCIDENTSTARTDATE"]).dt.year
    d["destroyed"] = d["DAMAGE"].str.startswith("Destroyed") & ~d["STRUCTURETYPE"].isin(EXCLUDED_TYPES)

    apn = d["APN"].astype(str).str.replace("-", "").str.strip().str[:9]
    in_parcel = gpd.sjoin(d[["geometry"]], parcels[[id_col, "geometry"]], predicate="within")
    in_parcel = in_parcel[~in_parcel.index.duplicated()][id_col]
    d[id_col] = apn.where(apn.isin(set(parcels[id_col])), in_parcel.reindex(d.index))

    year = pd.to_numeric(d["YEARBUILT"], errors="coerce")
    d["dins_year_built"] = year.where((year >= min_year) & (year < d["fire_year"]))
    return d


def match_footprints(dins, footprints, buildings, id_col="PRCL_ID", match_m=15):
    """Find footprints of destroyed buildings and post-fire replacements.

    Each footprint is matched to its nearest DINS point within match_m (any damage level).
    - **Survivor**: the nearest point is an undamaged or damaged (not destroyed) record.
    - **Replacement**: a building on a parcel with a destroyed record that was rebuilt (the parcel's main building
      was built in or after the fire year), unless it's a survivor or a main building built before the fire.
    - **Destroyed footprint**: the nearest point is a destroyed record and the building isn't a replacement.
      The footprint is the burned building, still in the footprint data.

    Parameters
    ----------
    dins : GeoDataFrame from prepare_dins.
    footprints : GeoDataFrame of footprints, indexed like buildings.
    buildings : DataFrame with id_col, role and year_built (from label_main_and_accessory).

    Returns
    -------
    DataFrame indexed like buildings with destroyed_year (fire year, NaN if not destroyed), replacement (bool),
    replaces_fire_year, survivor (bool) and dins_index (the matched destroyed record).
    """
    fp = footprints[["geometry"]].to_crs(dins.crs)
    near = gpd.sjoin_nearest(fp, dins[["destroyed", "fire_year", "geometry"]], max_distance=match_m, distance_col="dist_m")
    near = near.sort_values("dist_m")
    near = near[~near.index.duplicated()].reindex(buildings.index)
    survivor = near["destroyed"].eq(False)

    destroyed = dins[dins["destroyed"]]
    fire = buildings[id_col].map(destroyed.groupby(id_col)["fire_year"].max())
    main = buildings["role"].str.startswith("main")
    parcel_main_year = buildings[id_col].map(buildings.loc[main].groupby(id_col)["year_built"].max())
    rebuilt = (parcel_main_year >= fire).fillna(False)
    old_main = main & (buildings["year_built"] < fire)

    out = pd.DataFrame(index=buildings.index)
    out["survivor"] = survivor
    out["replacement"] = rebuilt & ~survivor & ~old_main
    out["replaces_fire_year"] = fire.where(out["replacement"])
    hit = near["destroyed"].eq(True) & ~out["replacement"]
    out["destroyed_year"] = near["fire_year"].where(hit)
    out["dins_index"] = near["index_right"].where(hit)
    return out


def missing_buildings(dins, matched, footprints, start_label):
    """Destroyed DINS records with no matched footprint, as square footprints centered on the DINS point.

    Each square has the median area of the matched destroyed footprints of the same STRUCTURECATEGORY
    (or of all matched destroyed footprints if a category has none). Index labels start at start_label.
    """
    destroyed = dins[dins["destroyed"]]
    claimed = set(matched["dins_index"].dropna().astype(int))
    missing = destroyed[~destroyed.index.isin(claimed)].copy()

    matched_area = footprints.geometry.area.loc[matched["dins_index"].dropna().index]
    category = dins.loc[matched["dins_index"].dropna().astype(int), "STRUCTURECATEGORY"].to_numpy()
    typical = matched_area.groupby(category).median()
    area = missing["STRUCTURECATEGORY"].map(typical).fillna(matched_area.median())

    half = np.sqrt(area.to_numpy()) / 2
    x, y = missing.geometry.x.to_numpy(), missing.geometry.y.to_numpy()
    squares = shapely.box(x - half, y - half, x + half, y + half)
    out = gpd.GeoDataFrame(missing.drop(columns="geometry"), geometry=squares, crs=dins.crs)
    out["typical_area_m2"] = area.to_numpy()
    out["dins_index"] = missing.index
    out.index = pd.RangeIndex(start_label, start_label + len(out))
    return out


def pairs_within(new, others, max_distance_m):
    """Pairs between buildings in `new` and in `others` (or within `new`) closer than max_distance_m.

    Returns a DataFrame with i, j (index labels, i < j) and distance_m, in the format of temporal_density.load_edges.
    """
    allg = pd.concat([others[["geometry"]].to_crs(new.crs), new[["geometry"]]])
    hits = gpd.sjoin(new[["geometry"]], allg, predicate="dwithin", distance=max_distance_m)
    hits = hits[hits.index != hits["index_right"]]
    dist = shapely.distance(new.geometry.loc[hits.index].values, allg.geometry.loc[hits["index_right"]].values)
    pairs = pd.DataFrame({"i": hits.index.to_numpy(), "j": hits["index_right"].to_numpy(), "distance_m": dist})
    pairs[["i", "j"]] = np.sort(pairs[["i", "j"]].to_numpy(), axis=1)
    return pairs[pairs["distance_m"] < max_distance_m].drop_duplicates(["i", "j"]).reset_index(drop=True)
