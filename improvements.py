"""Year built and building role for each assessor improvement (Oregon ORCATS "stat classes").

Built for Deschutes County's Property Class/Stat Class table, which has one row per improvement on each tax
lot: STAT_CLASS (code), STAT_CLASS_DESC, YEAR_BUILT, TOTAL_SQFT. Stat class codes are set by each county's
assessor, so check the rules below against another county's codes before reusing them.

Roles:
- "main dwelling": houses, condos, townhouses, duplexes to fourplexes, manufactured homes, apartment buildings
- "ADU": accessory dwelling units (codes like 13A, 14A)
- "accessory building": sheds, barns, shops, lean-tos, covers, apartment garages and amenity buildings
- "nonresidential building": commercial, industrial and public buildings
- "not a building": yard improvements, fixtures and equipment, fences, billboards, manufactured home
  accessories (decks, skirting), golf courses, RV and mobile home parks (the land improvements, not the homes)
"""

from datetime import date

import numpy as np
import pandas as pd

ROLES = ["main dwelling", "ADU", "accessory building", "nonresidential building", "not a building"]

# Descriptions (substrings, case-insensitive) that are not buildings, whatever their code
NOT_BUILDINGS = [
    "other improvements", "yard improvements", "fixtures", "mach.", "machinery", "manf. strct. accessories",
    "corral fence", "billboard", "golf course", "rv park", "mobile home park", "lease hold", "ffe",
    "transmission tower", "water storage", "used in a prior year",
]
# Dwellings among the commercial (5xx) codes
COMMERCIAL_DWELLINGS = ["dwellings - apartment", "dwellings - condominium"]


def improvement_role(stat_class, desc):
    """Role of one improvement from its stat class code and description (see the module docstring)."""
    d = str(desc).lower()
    code = str(stat_class).strip()
    if any(k in d for k in NOT_BUILDINGS):
        return "not a building"
    if "adu" in d or code.upper().endswith("A"):
        return "ADU"
    try:
        c = int(code)
    except ValueError:
        return "not a building"
    if 100 <= c < 300 or 400 <= c < 500:
        return "main dwelling"
    if 300 <= c < 400:
        return "accessory building"
    if 700 <= c < 800:
        return "main dwelling" if "units" in d else "accessory building"
    if any(k in d for k in COMMERCIAL_DWELLINGS):
        return "main dwelling"
    return "nonresidential building"


def classify_improvements(imps, min_year=1800, max_year=None):
    """Add year_built (NaN outside min_year-max_year, e.g. 0 or 2060) and role to an improvements table.

    max_year defaults to this year.
    """
    max_year = max_year or date.today().year
    out = imps.copy()
    year = pd.to_numeric(out["YEAR_BUILT"], errors="coerce")
    out["year_built"] = year.where((year >= min_year) & (year <= max_year))
    out["sqft"] = pd.to_numeric(out["TOTAL_SQFT"], errors="coerce")
    roles = {key: improvement_role(*key) for key in out[["STAT_CLASS", "STAT_CLASS_DESC"]].drop_duplicates().itertuples(index=False)}
    out["role"] = [roles[key] for key in zip(out["STAT_CLASS"], out["STAT_CLASS_DESC"])]
    return out


def lot_summary(imps, lot_col="TAXLOT"):
    """One row per tax lot: counts of improvements by role and the first and last year built of each.

    imps: output of classify_improvements. Returns a DataFrame indexed by lot with columns
    n_<role>, first_<role> and last_<role> (roles with spaces as underscores), and first_building
    (earliest year of any building: every role except "not a building").
    """
    key = imps["role"].str.replace(" ", "_")
    counts = pd.crosstab(imps[lot_col], key).add_prefix("n_")
    years = imps.groupby([imps[lot_col], key])["year_built"].agg(["min", "max"]).unstack()
    first = years["min"].add_prefix("first_")
    last = years["max"].add_prefix("last_")
    out = counts.join(first).join(last)
    buildings = imps[imps["role"] != "not a building"]
    out["first_building"] = buildings.groupby(lot_col)["year_built"].min()
    return out


SQFT_TO_M2 = 0.09290304
BUILDING_ROLES = ["main dwelling", "ADU", "accessory building", "nonresidential building"]


def expected_footprint_m2(imps):
    """Rough ground-floor area of each improvement from its floor area: half for two-story buildings.

    Used only to rank the buildings on a lot by size, so it doesn't need to be exact.
    """
    two_story = imps["STAT_CLASS_DESC"].str.contains("two story", case=False, na=False)
    sqft = imps["sqft"].where(imps["sqft"] > 0)   # 0 sq ft means not recorded
    return sqft * SQFT_TO_M2 * np.where(two_story, 0.5, 1.0)


def match_footprints_to_improvements(assigned, imps, lot_col="TAXLOT"):
    """Give each footprint the improvement (and year built) it most likely is, within its tax lot.

    assigned: footprints with their lot (assign_footprints_to_parcels output: lot_col, fp_area_m2).
    imps: classify_improvements output. Only buildings are matched (not "not a building" rows).
    On each lot, footprints are ranked by area and buildings by expected ground-floor area
    (expected_footprint_m2), and the two lists are paired in order: the largest footprint with the largest
    building, and so on. When a lot has more footprints than buildings, the smallest footprints are left
    unmatched; when it has fewer, the smallest buildings are (often sheds too small to be in the footprints).

    Returns assigned with: imp_rank (1 = largest on the lot), match ("matched", "extra footprint" or
    "no lot") and, for matched footprints, the improvement's OBJECTID (imp_objectid), role, STAT_CLASS_DESC,
    year_built, sqft and area_ratio (footprint area / expected ground-floor area).
    Also returns the buildings left without a footprint.
    """
    b = imps[imps["role"].isin(BUILDING_ROLES)].copy()
    b["expected_m2"] = expected_footprint_m2(b)
    # Rank: larger first; ties broken by the main dwelling first, then by OBJECTID for a stable order
    b["role_order"] = b["role"].map({r: i for i, r in enumerate(BUILDING_ROLES)})
    # Buildings with no recorded size are ranked last on their lot
    b = b.sort_values([lot_col, "expected_m2", "role_order", "OBJECTID"], ascending=[True, False, True, True],
                      na_position="last")
    b["imp_rank"] = b.groupby(lot_col).cumcount() + 1

    fp = assigned.copy()
    has_lot = fp[lot_col].notna()
    order = fp[has_lot].sort_values([lot_col, "fp_area_m2"], ascending=[True, False])
    fp["imp_rank"] = order.groupby(lot_col).cumcount().add(1).reindex(fp.index)

    cols = {"OBJECTID": "imp_objectid", "role": "role", "STAT_CLASS_DESC": "STAT_CLASS_DESC",
            "year_built": "year_built", "sqft": "sqft", "expected_m2": "expected_m2"}
    keyed = b.set_index([lot_col, "imp_rank"])[list(cols)].rename(columns=cols)
    out = fp.join(keyed, on=[lot_col, "imp_rank"])
    out["match"] = np.select([~has_lot, out["imp_objectid"].notna()], ["no lot", "matched"], default="extra footprint")
    out["area_ratio"] = out["fp_area_m2"] / out["expected_m2"]
    out = out.drop(columns="expected_m2")

    matched = set(zip(out.loc[out["match"] == "matched", lot_col], out.loc[out["match"] == "matched", "imp_rank"]))
    unmatched = b[[(lot, r) not in matched for lot, r in zip(b[lot_col], b["imp_rank"])]]
    return out, unmatched
