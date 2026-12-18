"""Flag buildings as inside or outside the high wildfire risk area under two definitions (Phase 2)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features
from rasterio.windows import from_bounds

#FHSZ levels counted as high risk (FHSZ_Description values)
FHSZ_HIGH = ["High", "Very High"]


def building_points(footprints):
    """One point per building, guaranteed to fall inside its footprint (unlike the centroid of an L-shaped building)."""
    return footprints.geometry.representative_point()


def flag_fhsz(points, fhsz, high=FHSZ_HIGH):
    """FHSZ zone of each building point.

    Returns a DataFrame indexed like points with fhsz_level (Moderate / High / Very High, or "No zone"),
    fhsz_class (the 7-class name, e.g. "SRA Very High") and fhsz_high (level in `high`).
    A point in overlapping zone polygons gets the highest level.
    """
    pts = gpd.GeoDataFrame(geometry=points.to_crs(fhsz.crs))
    hits = gpd.sjoin(pts, fhsz[["FHSZ", "FHSZ_Description", "FHSZ_7Class", "geometry"]], predicate="within")
    hits = hits.sort_values("FHSZ", ascending=False)
    hits = hits[~hits.index.duplicated()]
    out = pd.DataFrame(index=points.index)
    out["fhsz_level"] = hits["FHSZ_Description"].reindex(out.index).fillna("No zone")
    out["fhsz_class"] = hits["FHSZ_7Class"].reindex(out.index).fillna("No zone")
    out["fhsz_high"] = out["fhsz_level"].isin(high)
    return out


def sample_burn_probability(points, raster_path):
    """Burn probability of the raster pixel each building point falls in (NaN outside the raster or on nodata)."""
    with rasterio.open(raster_path) as src:
        pts = points.to_crs(src.crs)
        rows, cols = rasterio.transform.rowcol(src.transform, pts.x.to_numpy(), pts.y.to_numpy())
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        bp = src.read(1, masked=True).filled(np.nan)
    values = np.full(len(pts), np.nan)
    values[inside] = bp[rows[inside], cols[inside]]
    return pd.Series(values, index=points.index, name="burn_probability")


def distance_to_burn_probability(points, raster_path, threshold, margin_m=5000):
    """Distance (m) from each point to the nearest pixel with burn probability above threshold (0 inside one).

    Pixels are treated as 270 m squares, so the distance is to the edge of the nearest such pixel, not its center.
    Only the part of the raster within margin_m of the points is read, so distances larger than margin_m
    may be too large (a closer pixel could lie outside that area); use it for distances up to margin_m.
    Points with no such pixel in that area get infinity.
    """
    with rasterio.open(raster_path) as src:
        pts = points.to_crs(src.crs)
        xmin, ymin, xmax, ymax = pts.total_bounds
        window = from_bounds(xmin - margin_m, ymin - margin_m, xmax + margin_m, ymax + margin_m,
                             transform=src.transform).round_offsets().round_lengths()
        bp = src.read(1, window=window, masked=True, boundless=True, fill_value=src.nodata)
        transform = src.window_transform(window)

    above = bp.filled(0) > threshold
    polys = [shapely.geometry.shape(geom) for geom, _ in
             features.shapes(above.astype("uint8"), mask=above, transform=transform)]
    if not polys:
        return pd.Series(np.inf, index=points.index, name="distance_m")
    polys = np.array(polys)
    nearest = shapely.STRtree(polys).nearest(pts.values)
    return pd.Series(shapely.distance(pts.values, polys[nearest]), index=points.index, name="distance_m")


def flag_risk_areas(footprints, fhsz, riley_path, bp_threshold):
    """Flag each building under both risk definitions.

    Definition 1, FHSZ: the building is in a High or Very High Fire Hazard Severity Zone.
    Definition 2, Riley et al. (2025): the annual burn probability of the building's 270 m pixel is above bp_threshold.
    Also flags riley_burnable (burn probability > 0, the "wildland risk area" of Data_Exploration_Current.ipynb)
    as a reference.

    Returns a DataFrame indexed like footprints with the FHSZ columns from flag_fhsz, burn_probability,
    riley_high, riley_burnable and risk_both (high under both definitions).
    """
    points = building_points(footprints)
    out = flag_fhsz(points, fhsz)
    out["burn_probability"] = sample_burn_probability(points, riley_path)
    out["riley_high"] = out["burn_probability"] > bp_threshold
    out["riley_burnable"] = out["burn_probability"] > 0
    out["risk_both"] = out["fhsz_high"] & out["riley_high"]
    return out
