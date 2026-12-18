"""Boulder County, Colorado assessor tables as an "improvements" table for improvements.match_footprints_to_improvements.

Source: the Boulder County Assessor's property data download (https://bouldercounty.gov/property-and-land/assessor/data-download/),
CSV files refreshed daily, described in the Property Data Download Help Manual. Files used:
- Buildings.csv: one row per building section and floor (strap = account, bld_num = building, section_num).
  Rows with the same strap and bld_num are one building: ground floor = the sum of mainfloorSF, year = builtYear
  (the earliest of the building's rows). designCodeDscr says what it is ("2-3 Story", "TOOL SHED",
  "GARAGE DETACHED RESIDENTIAL", "SINGLE WIDE", "RETAIL", ...), bldgClassDscr the class.
- Account_Parcels.csv: strap -> Parcelno (one parcel per account; several accounts can share a parcel:
  condos, manufactured homes in parks).

Unlike Ada County, outbuildings are listed with their own year (sheds, detached garages, barns, studios), as in
Deschutes County. They have no recorded floor area (mainfloorSF 0), so on a lot they rank after the dwellings.

Roles (the same names as improvements.ROLES):
- "main dwelling": the largest dwelling on each parcel (houses, townhouses, condos, duplexes and triplexes),
  apartment buildings, and manufactured homes on parcels with no site-built dwelling or with 3 or more of them (parks)
- "ADU": further dwellings on the same parcel, and 1-2 manufactured homes on a parcel with a site-built dwelling
- "accessory building": sheds, garages, barns, studios, greenhouses and other outbuildings on residential and
  agricultural accounts
- "nonresidential building": commercial, industrial and public buildings
- "not a building": parking levels and structures, "NOT APPLICABLE", "UNFINISHED AREA" and purged rows
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# Designs that are dwellings (one housing unit or a building of units)
DWELLING_DESIGNS = {
    "2-3 Story", "1 Story - Ranch", "Split-level", "Bi-level", "A-Frame", "MODULAR",
    "1-Story Condo", "Multi-story Condo", "Multi-story Twnhm Style Condo", "1-Story Twnhm Style Condo",
    "Detached Multi-story Condo", "Detached 1 Story Condo", "MULTI STORY- TOWNHOUSE", "1-Story Twnhm",
    "PAIRED HOMES", "PATIO HOMES",
}
MANUFACTURED_DESIGNS = {"SINGLE WIDE", "DOUBLE WIDE", "TRIPLE WIDE"}
APARTMENT_DESIGNS = {"4-8 UNIT APTS", "9-29 UNIT APTS", "30+ UNIT APTS"}
NOT_BUILDING_DESIGNS = {"PARKING LEVELS", "UNDERGROUND PARKING STRUCTURE", "NOT APPLICABLE", "UNFINISHED AREA",
                        "PURGED MANUFACTURED HOME"}
# Classes whose non-dwelling buildings are outbuildings (not commercial or public buildings)
RESIDENTIAL_CLASSES = {
    "SINGLE FAM RES IMPROVEMENTS", "FARM/RANCH RESIDENTIAL IMPROVEMENTS", "OTHER BLDGS.-AGRICULTURAL", "ALL OTHER AG IMPS",
    "AGRICULTURAL PI", "RES IMP NOT INTEGRAL TO AG", "MANUFACTURED HOUSING IMPROVEMENTS", "NO VALUE RESIDENTIAL IMPS",
    "NO VALUE - MINOR STRUCTURE", "DUP/TRIPLEX IMPROVEMENTS", "CONDOS-IMPROVEMENTS", "RESID-OTHER",
    "EX COUNTY RES IMPS", "EX STATE RES IMPS", "EX FEDERAL RES IMPS", "EX POLITICAL SUB RES IMPS", "EX CHARITABLE RES IMPS",
    "EX RELIGIOUS RES IMPS", "EX PRIV SCHOOL RES IMPS",
}
# Manufactured homes on a parcel with at least this many are a park: all of them are main dwellings
PARK_MIN_HOMES = 3


def _year(s, min_year=1800, max_year=None):
    max_year = max_year or date.today().year
    y = pd.to_numeric(s, errors="coerce")
    return y.where((y >= min_year) & (y <= max_year))


def boulder_improvements(data_dir):
    """One row per building in Boulder County, in the shape improvements.match_footprints_to_improvements expects.

    data_dir: folder with Buildings.csv and Account_Parcels.csv.
    Returns columns TAXLOT (= Parcelno), OBJECTID (strap|bld_num), strap, source (the class), STAT_CLASS_DESC
    (the design; never "two story", so sqft is the ground floor), sqft (ground-floor sq ft, NaN if not recorded),
    year_built, kind (dwelling, manufactured, apartments, outbuilding, nonresidential, not a building), role.
    """
    data_dir = Path(data_dir)
    b = pd.read_csv(data_dir / "Buildings.csv", dtype=str)
    ap = pd.read_csv(data_dir / "Account_Parcels.csv", dtype=str).drop_duplicates("strap")
    for c in ["designCodeDscr", "bldgClassDscr"]:
        b[c] = b[c].fillna("").str.strip()
    b["mainfloorSF"] = pd.to_numeric(b["mainfloorSF"], errors="coerce").fillna(0)
    b["year"] = _year(b["builtYear"])
    b["section1"] = b["section_num"] == "1"

    # One row per building: the design and class of its first section, the earliest year, the ground floor summed
    b = b.sort_values(["strap", "bld_num", "section1"], ascending=[True, True, False])
    g = b.groupby(["strap", "bld_num"], sort=False)
    out = g.agg(design=("designCodeDscr", "first"), cls=("bldgClassDscr", "first"),
                year_built=("year", "min"), sqft=("mainfloorSF", "sum")).reset_index()
    out["sqft"] = out["sqft"].where(out["sqft"] > 0)
    out = out.merge(ap, on="strap", how="left").rename(columns={"Parcelno": "TAXLOT"})

    residential_class = out["cls"].str.upper().isin(RESIDENTIAL_CLASSES)
    out["kind"] = np.select(
        [out["design"].isin(NOT_BUILDING_DESIGNS), out["design"].isin(DWELLING_DESIGNS),
         out["design"].isin(MANUFACTURED_DESIGNS), out["design"].isin(APARTMENT_DESIGNS) | out["cls"].str.contains("MULTI-UNITS|HOUSING AUTHORITY", regex=True),
         residential_class],
        ["not a building", "dwelling", "manufactured", "apartments", "outbuilding"], default="nonresidential")

    # Roles: the largest dwelling on a parcel is the main dwelling (ties: earliest year, then account), further
    # dwellings are ADUs; manufactured homes are main dwellings unless their parcel has a site-built dwelling
    out["role"] = out["kind"].map({"not a building": "not a building", "outbuilding": "accessory building",
                                   "nonresidential": "nonresidential building", "apartments": "main dwelling"})
    dw = out[out["kind"] == "dwelling"].sort_values(["TAXLOT", "sqft", "year_built", "strap"], ascending=[True, False, True, True],
                                                     na_position="last")
    first = ~dw["TAXLOT"].duplicated() | dw["TAXLOT"].isna()
    out.loc[dw.index, "role"] = np.where(first, "main dwelling", "ADU")
    has_site_built = set(dw["TAXLOT"].dropna())
    mh = out["kind"] == "manufactured"
    n_mh = out.loc[mh].groupby("TAXLOT").size()
    park = out.loc[mh, "TAXLOT"].map(n_mh).fillna(1) >= PARK_MIN_HOMES
    out.loc[mh, "role"] = np.where(out.loc[mh, "TAXLOT"].isin(has_site_built) & ~park, "ADU", "main dwelling")

    out["OBJECTID"] = out["strap"] + "|" + out["bld_num"]
    out["source"] = out["cls"].str.lower()
    out["STAT_CLASS_DESC"] = out["design"]
    return out[["TAXLOT", "OBJECTID", "strap", "source", "STAT_CLASS_DESC", "sqft", "year_built", "kind", "role"]]


def marshall_rebuilds(improvements, lots, destroyed_lots, fire_year=2021, sub_col="SubCode"):
    """Give buildings rebuilt after the Marshall Fire (Dec. 30, 2021) an estimated pre-fire year.

    The assessor's tables only hold today's buildings, so on a parcel whose home was destroyed the rebuilt home has
    a year of 2022 or later and the burned one is gone. For the decade-by-decade analysis the parcel had a building
    before the fire, so buildings built after fire_year on destroyed parcels get the median year of the main
    dwellings built by fire_year on non-destroyed parcels in the same subdivision (sub_col of lots), or the county
    median if the subdivision has none. (Homes built after the fire are left out of the reference: in subdivisions
    that burned almost entirely, most surviving neighbors are new.)

    improvements: boulder_improvements output. lots: parcels with TAXLOT and sub_col. destroyed_lots: TAXLOTs
    with a destroyed home. Returns a copy with year_built replaced for those buildings, the rebuild's own year
    in year_rebuilt, and a boolean marshall_rebuild.
    """
    imps = improvements.copy()
    imps["year_rebuilt"] = np.nan
    sub = imps["TAXLOT"].map(lots.drop_duplicates("TAXLOT").set_index("TAXLOT")[sub_col])
    destroyed = imps["TAXLOT"].isin(set(destroyed_lots))
    rebuilt = destroyed & (imps["year_built"] > fire_year)
    ref = imps[~destroyed & (imps["role"] == "main dwelling") & (imps["year_built"] <= fire_year)]   # pre-fire homes only
    by_sub = ref.groupby(sub.loc[ref.index])["year_built"].median()
    fallback = ref["year_built"].median()
    est = sub.loc[rebuilt].map(by_sub).fillna(fallback).round()
    imps.loc[rebuilt, "year_rebuilt"] = imps.loc[rebuilt, "year_built"]
    imps.loc[rebuilt, "year_built"] = est
    imps["marshall_rebuild"] = rebuilt
    return imps
