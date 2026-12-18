"""Ada County, Idaho assessor tables as an "improvements" table for improvements.match_footprints_to_improvements.

Source: the Ada County Assessor's parcel characteristics download (parcelCharacteristics.zip; dBASE tables,
described in the assessor's GIS user guide). Use is limited to personal and business use: no resale or
redistribution, so only summaries should leave this machine.

Tables used (joined on PARCEL, the same key as the county's parcel polygons):
- resichar: residential dwellings, one row per dwelling (YEARBUILT, GRFLSQFT ground floor, UPFLSQFT upper floors,
  RESDESIGN, OCCDATE). 99% of parcels have one row; parcels with several dwellings have a row (and year) each.
- commchar: commercial improvements, mostly one row per parcel (YRBLT, GRFLSQFT, TOTALSQFT, UNITS).
- patpmfg: manufactured homes (MYEARBUILT, MTOTALSQFT), placed on the real parcel MREALPARCL.

There are no rows for sheds, shops or detached garages: resichar only gives the general-purpose building's floor
area (GPBUILDING), with no year. So on a lot, footprints beyond the recorded dwellings are left undated.

Roles (the same names as improvements.ROLES):
- "main dwelling": the largest site-built dwelling on each parcel, manufactured homes on parcels with no site-built
  dwelling (mostly manufactured home parks), and commercial rows with
  housing units (apartment buildings)
- "ADU": further site-built dwellings on the same parcel, and manufactured homes on a parcel with a site-built one
- "nonresidential building": other commercial rows
- "not a building": commercial rows under 100 sq ft of ground floor (cell towers, signs and the like)
"""

from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

MIN_BUILDING_SQFT = 100


def _read(path):
    return pd.DataFrame(gpd.read_file(path, ignore_geometry=True))


def _year(s, min_year=1800, max_year=None):
    max_year = max_year or date.today().year
    y = pd.to_numeric(s, errors="coerce")
    return y.where((y >= min_year) & (y <= max_year))


def ada_improvements(char_dir):
    """One row per recorded building in Ada County, in the shape improvements.match_footprints_to_improvements expects.

    char_dir: folder with resichar.dbf, commchar.dbf and patpmfg.dbf.
    Returns columns TAXLOT (= PARCEL), OBJECTID (unique), source, STAT_CLASS_DESC (a short description; never
    "two story", so sqft is taken as the ground floor), sqft (ground-floor sq ft), year_built, occ_date, role.
    """
    char_dir = Path(char_dir)
    res = _read(char_dir / "resichar.dbf")
    com = _read(char_dir / "commchar.dbf")
    mfg = _read(char_dir / "patpmfg.dbf")

    res_rows = pd.DataFrame({
        "TAXLOT": res["PARCEL"].str.strip(),
        "source": "residential",
        "STAT_CLASS_DESC": "dwelling (design " + res["RESDESIGN"].astype(str).str.strip() + ")",
        "sqft": pd.to_numeric(res["GRFLSQFT"], errors="coerce"),
        "year_built": _year(res["YEARBUILT"]),
        "occ_date": pd.to_datetime(res["OCCDATE"].astype(str), errors="coerce", format="%Y-%m-%d").where(lambda d: d.dt.year > 1901),
        "dwelling": True,
    })
    mfg_rows = pd.DataFrame({
        "TAXLOT": mfg["MREALPARCL"].str.strip(),
        "source": "manufactured home",
        "STAT_CLASS_DESC": "manufactured home",
        "sqft": pd.to_numeric(mfg["MTOTALSQFT"], errors="coerce"),
        "year_built": _year(mfg["MYEARBUILT"]),
        "occ_date": pd.NaT,
        "dwelling": True,
    })
    com_sqft = pd.to_numeric(com["GRFLSQFT"], errors="coerce")
    com_rows = pd.DataFrame({
        "TAXLOT": com["PARCEL"].str.strip(),
        "source": "commercial",
        "STAT_CLASS_DESC": "commercial category " + com["COMCATCODE"].astype(str),
        "sqft": com_sqft,
        "year_built": _year(com["YRBLT"]),
        "occ_date": pd.NaT,
        "dwelling": False,
        "units": pd.to_numeric(com["UNITS"], errors="coerce").fillna(0),
    })
    out = pd.concat([res_rows, mfg_rows, com_rows], ignore_index=True)
    out = out[out["TAXLOT"].notna() & (out["TAXLOT"] != "")]
    out["units"] = out["units"].fillna(0)

    # Site-built dwellings: the largest on each parcel is the main dwelling, the rest are ADUs (second dwellings).
    # Manufactured homes: ADUs on a parcel that has a site-built dwelling; otherwise each one is a main dwelling
    # (most are in manufactured home parks, many homes on one parcel)
    role = pd.Series("nonresidential building", index=out.index)
    site = out[out["source"] == "residential"].sort_values(["TAXLOT", "sqft", "year_built"], ascending=[True, False, True])
    rank = site.groupby("TAXLOT").cumcount()
    role[rank.index] = np.where(rank == 0, "main dwelling", "ADU")
    mh = out["source"] == "manufactured home"
    role[mh] = np.where(out.loc[mh, "TAXLOT"].isin(site["TAXLOT"]), "ADU", "main dwelling")
    com_idx = out.index[~out["dwelling"]]
    role[com_idx] = np.select(
        [out.loc[com_idx, "sqft"].fillna(0) < MIN_BUILDING_SQFT, out.loc[com_idx, "units"] > 0],
        ["not a building", "main dwelling"], default="nonresidential building")
    out["role"] = role
    out["OBJECTID"] = np.arange(1, len(out) + 1)
    return out.drop(columns=["dwelling", "units"]).reset_index(drop=True)
