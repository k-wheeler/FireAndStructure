"""Rebuild each building's distance class (< 20 ft, 20-30 ft, >= 30 ft) at the end of each decade (Phase 4)."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

FT_TO_M = 0.3048
#Hedayati et al. (2026) cutoffs, as in Data_Exploration_Current.ipynb
HARDENING_CUTOFF = 20 * FT_TO_M         # < 20 ft: unlikely to survive
LIKELY_SURVIVAL_CUTOFF = 30 * FT_TO_M   # >= 30 ft: likely to survive

CLASSES = ["< 20 ft", "20-30 ft", ">= 30 ft"]
NOT_BUILT = "not yet built"
DESTROYED = "destroyed"
REPLACEMENT = "not yet built (replacement)"
PRESENT = np.inf   # the "year" of today's footprint snapshot: every building in the snapshot stands


def load_edges(nodes, edges_path, max_distance_m=LIKELY_SURVIVAL_CUTOFF):
    """Building pairs closer than max_distance_m, as index labels of `nodes`.

    Reads the VP edges file for the buildings in `nodes`, keeping pairs where both buildings are in `nodes`.
    The VP edges file leaves out buildings that touch or overlap (distance 0), so those pairs are added from
    the footprint geometry.

    Returns a DataFrame with i, j (index labels of nodes, i < j) and distance_m.
    """
    ids = nodes["objectid"].dropna()
    table = ds.dataset(edges_path).to_table(
        columns=["objectid1", "objectid2", "distance"],
        filter=ds.field("objectid1").isin(pa.array(ids.unique())) & (ds.field("distance") < max_distance_m))
    e = table.to_pandas()
    label = pd.Series(ids.index, index=ids.to_numpy())
    e = e[e["objectid2"].isin(label.index)]
    pairs = pd.DataFrame({"i": label.loc[e["objectid1"]].to_numpy(), "j": label.loc[e["objectid2"]].to_numpy(),
                          "distance_m": e["distance"].to_numpy()})

    geoms = nodes[["geometry"]]
    touch = gpd.sjoin(geoms, geoms, predicate="intersects")
    touch = touch[touch.index != touch["index_right"]]
    touching = pd.DataFrame({"i": touch.index.to_numpy(), "j": touch["index_right"].to_numpy(), "distance_m": 0.0})

    pairs = pd.concat([pairs, touching], ignore_index=True)
    pairs[["i", "j"]] = np.sort(pairs[["i", "j"]].to_numpy(), axis=1)
    return (pairs.sort_values("distance_m").drop_duplicates(["i", "j"])
                 .sort_values(["i", "j"]).reset_index(drop=True))


def first_years(buildings, undated, id_col="PRCL_ID", destroyed_col="destroyed_year"):
    """Year each building first stands, under one of two brackets for buildings with no year built.

    Buildings that aren't accessory structures use their own year_built (main buildings: the parcel's year built;
    destroyed buildings added from DINS: the DINS year built, if any). For the others:
    - undated="early" (the lower bound on change): accessory structures date to their parcel's main building;
      undated buildings, and accessory structures whose main building is undated, have stood since before the first decade.
    - undated="late" (the upper bound on change): every undated building first appears in today's snapshot.

    Buildings destroyed by fire (destroyed_col, the fire year) must have been built before the fire. A year in or after
    the fire year (e.g. an accessory structure dated to the parcel's rebuilt house) counts as undated, and in the late
    bracket an undated destroyed building gets the fire year, so it never stands at a decade's end before the fire.
    """
    if undated not in ("early", "late"):
        raise ValueError('undated must be "early" or "late"')
    main = buildings["role"].str.startswith("main")
    accessory = buildings["role"] == "accessory"
    year = buildings["year_built"].where(~accessory)
    if undated == "early":
        parcel_year = buildings.loc[main].groupby(id_col)["year_built"].min()
        year = year.fillna(buildings[id_col].map(parcel_year).where(accessory))

    fire = buildings[destroyed_col] if destroyed_col in buildings else pd.Series(np.nan, index=buildings.index)
    year = year.where(~(fire.notna() & (year >= fire)))
    if undated == "early":
        return year.fillna(-np.inf)
    return year.fillna(fire).fillna(PRESENT)


def _standing(first_year, last_year, index, t):
    """Buildings standing at the end of year t: built by t and not destroyed by t (by position)."""
    fy = first_year.reindex(index).to_numpy()
    built = fy <= t
    if last_year is None:
        return built, np.zeros(len(index), bool)
    gone = last_year.reindex(index).to_numpy() <= t
    return built & ~gone, built & gone


def _nearest(edges, standing, n):
    """Distance from each building (by position) to its nearest standing neighbor (inf if none)."""
    e = edges[standing[edges["i_pos"]] & standing[edges["j_pos"]]]
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, e["i_pos"].to_numpy(), e["distance_m"].to_numpy())
    np.minimum.at(nearest, e["j_pos"].to_numpy(), e["distance_m"].to_numpy())
    return nearest


def _positions(buildings, edges):
    edges = edges.copy()
    edges["i_pos"] = buildings.index.get_indexer(edges["i"])
    edges["j_pos"] = buildings.index.get_indexer(edges["j"])
    return edges[(edges["i_pos"] >= 0) & (edges["j_pos"] >= 0)]


def classify(nearest, standing, destroyed=None, cutoffs=(HARDENING_CUTOFF, LIKELY_SURVIVAL_CUTOFF)):
    """Distance class from the nearest-neighbor distance; "destroyed" or "not yet built" where the building isn't standing."""
    destroyed = np.zeros(len(standing), bool) if destroyed is None else destroyed
    return np.select([destroyed, ~standing, nearest < cutoffs[0], nearest < cutoffs[1]],
                     [DESTROYED, NOT_BUILT, CLASSES[0], CLASSES[1]], default=CLASSES[2])


def classes_by_year(buildings, edges, first_year, years, cutoffs=(HARDENING_CUTOFF, LIKELY_SURVIVAL_CUTOFF), last_year=None):
    """Distance class of every building at the end of each year in `years` (use PRESENT for today's snapshot).

    A building stands at year t if first_year <= t and it wasn't destroyed by t (last_year, the fire year, > t).
    Its class is set by its nearest neighbor that also stands at t.
    Distances don't need recalculating: removing buildings doesn't change the distances among those that remain.

    Returns (classes, nearest): DataFrames indexed like buildings with one column per year.
    """
    edges = _positions(buildings, edges)
    classes, nearest = {}, {}
    for t in years:
        standing, destroyed = _standing(first_year, last_year, buildings.index, t)
        near = _nearest(edges, standing, len(buildings))
        nearest[t] = np.where(standing, near, np.nan)
        classes[t] = classify(near, standing, destroyed, cutoffs)
    return (pd.DataFrame(classes, index=buildings.index), pd.DataFrame(nearest, index=buildings.index))


def neighbor_counts(buildings, edges, first_year, t, cutoffs=(HARDENING_CUTOFF, LIKELY_SURVIVAL_CUTOFF), last_year=None):
    """Number of standing neighbors of each building within < 20 ft and 20-30 ft at year t (NaN if not standing)."""
    edges = _positions(buildings, edges)
    standing, _ = _standing(first_year, last_year, buildings.index, t)
    e = edges[standing[edges["i_pos"]] & standing[edges["j_pos"]]]
    out = {}
    for label, sel in [(CLASSES[0], e["distance_m"] < cutoffs[0]),
                       (CLASSES[1], (e["distance_m"] >= cutoffs[0]) & (e["distance_m"] < cutoffs[1]))]:
        counts = (np.bincount(e.loc[sel, "i_pos"], minlength=len(buildings))
                  + np.bincount(e.loc[sel, "j_pos"], minlength=len(buildings)))
        out[f"neighbors {label}"] = np.where(standing, counts, np.nan)
    return pd.DataFrame(out, index=buildings.index)


def prevalence(classes, groups, base_year):
    """Count and share of standing buildings in each distance class, by year and group.

    groups: dict of label -> boolean Series (indexed like classes) selecting the buildings in each group.
    Also gives each class's change in share and ratio of counts relative to base_year.
    """
    rows = []
    for label, sel in groups.items():
        for t in classes.columns:
            c = classes.loc[sel, t]
            c = c[c.isin(CLASSES)]
            counts = c.value_counts().reindex(CLASSES, fill_value=0)
            for cls in CLASSES:
                rows.append({"group": label, "year": t, "class": cls, "buildings": counts[cls],
                             "share": counts[cls] / max(len(c), 1)})
    out = pd.DataFrame(rows)
    base = out[out["year"] == base_year].set_index(["group", "class"])
    key = pd.MultiIndex.from_frame(out[["group", "class"]])
    out["share_change_since_base"] = out["share"].to_numpy() - base["share"].reindex(key).to_numpy()
    base_count = base["buildings"].reindex(key).to_numpy().astype(float)
    #Ratio is undefined (NaN) where the class had no buildings in base_year
    out["count_ratio_to_base"] = np.divide(out["buildings"].to_numpy(), base_count,
                                           out=np.full(len(out), np.nan), where=base_count > 0)
    return out


def transition_matrix(classes, y0, y1, sel=None, replacement=None):
    """Buildings by class at the start year y0 (rows) and at the end year y1 (columns).

    Rows include "not yet built" (new buildings) and, if `replacement` (boolean Series) is given,
    "not yet built (replacement)" for post-fire rebuilds. Columns include "destroyed".
    """
    start = classes[y0].copy()
    if replacement is not None:
        start[(start == NOT_BUILT) & replacement.reindex(start.index).fillna(False).astype(bool)] = REPLACEMENT
    c = pd.DataFrame({"start": start, "end": classes[y1]})
    if sel is not None:
        c = c[sel.reindex(c.index).fillna(False).astype(bool)]
    rows, cols = [NOT_BUILT, REPLACEMENT] + CLASSES, CLASSES + [DESTROYED]
    order = [NOT_BUILT, REPLACEMENT, DESTROYED] + CLASSES
    m = (pd.crosstab(pd.Categorical(c["start"], order), pd.Categorical(c["end"], order), dropna=False)
           .rename_axis(index="class at start", columns="class at end")
           .loc[rows, cols])
    return m if replacement is not None else m.drop(index=REPLACEMENT)


def closer_move_causes(buildings, edges, first_year, classes, y0, y1, cutoffs=(HARDENING_CUTOFF, LIKELY_SURVIVAL_CUTOFF)):
    """For each building that moves to a closer class between y0 and y1, the new neighbor that caused it.

    Only a new neighbor can move a standing building to a closer class (without demolitions in the data).
    The cause is the nearest neighbor that first stands after y0 and by y1 and is within the new class's distance.
    Returns a DataFrame with building, neighbor (index labels), distance_m, from_class and to_class.
    """
    rank = {cls: k for k, cls in enumerate(CLASSES)}
    c0, c1 = classes[y0], classes[y1]
    moved = c0.map(rank) > c1.map(rank)
    upper = {CLASSES[0]: cutoffs[0], CLASSES[1]: cutoffs[1]}
    fy = first_year.reindex(buildings.index)

    both = pd.concat([edges[["i", "j", "distance_m"]],
                      edges.rename(columns={"i": "j", "j": "i"})[["i", "j", "distance_m"]]], ignore_index=True)
    both = both[both["i"].isin(moved[moved].index)]
    new = (fy.reindex(both["j"]).to_numpy() > y0) & (fy.reindex(both["j"]).to_numpy() <= y1)
    both = both[new]
    both = both[both["distance_m"].to_numpy() < c1.reindex(both["i"]).map(upper).to_numpy()]
    best = both.sort_values("distance_m").drop_duplicates("i")
    return pd.DataFrame({"building": best["i"].to_numpy(), "neighbor": best["j"].to_numpy(),
                         "distance_m": best["distance_m"].to_numpy(),
                         "from_class": c0.reindex(best["i"]).to_numpy(), "to_class": c1.reindex(best["i"]).to_numpy()})


def farther_move_causes(buildings, edges, last_year, classes, y0, y1, cutoffs=(HARDENING_CUTOFF, LIKELY_SURVIVAL_CUTOFF)):
    """For each building that moves to a farther class between y0 and y1, the destroyed neighbor that caused it.

    Only the loss of a neighbor can move a building to a farther class; here that means a fire (DINS).
    The cause is the nearest neighbor destroyed after y0 and by y1 that was within the old class's distance.
    Returns a DataFrame with building, neighbor, distance_m, from_class and to_class.
    """
    rank = {cls: k for k, cls in enumerate(CLASSES)}
    c0, c1 = classes[y0], classes[y1]
    moved = c0.map(rank) < c1.map(rank)
    upper = {CLASSES[0]: cutoffs[0], CLASSES[1]: cutoffs[1]}
    gone = last_year.reindex(buildings.index)

    both = pd.concat([edges[["i", "j", "distance_m"]],
                      edges.rename(columns={"i": "j", "j": "i"})[["i", "j", "distance_m"]]], ignore_index=True)
    both = both[both["i"].isin(moved[moved].index)]
    g = gone.reindex(both["j"]).to_numpy()
    both = both[(g > y0) & (g <= y1)]
    both = both[both["distance_m"].to_numpy() < c0.reindex(both["i"]).map(upper).to_numpy()]
    best = both.sort_values("distance_m").drop_duplicates("i")
    return pd.DataFrame({"building": best["i"].to_numpy(), "neighbor": best["j"].to_numpy(),
                         "distance_m": best["distance_m"].to_numpy(),
                         "from_class": c0.reindex(best["i"]).to_numpy(), "to_class": c1.reindex(best["i"]).to_numpy()})


def plot_class_flows(classes, years, labels=None, ax=None, title=None):
    """Alluvial chart of buildings flowing between distance classes (and from "not yet built") across years."""
    order = [NOT_BUILT, CLASSES[2], CLASSES[1], CLASSES[0], DESTROYED]
    colors = {NOT_BUILT: "whitesmoke", CLASSES[2]: "tab:green", CLASSES[1]: "tab:orange", CLASSES[0]: "tab:red",
              DESTROYED: "dimgray"}
    labels = labels or [str(y) for y in years]
    ax = ax or plt.gca()
    width, total = 0.18, len(classes)
    for k, t in enumerate(years):
        bottom = 0
        for cls in order:
            n = (classes[t] == cls).sum()
            ax.bar(k, n, width, bottom=bottom, color=colors[cls], edgecolor="gray", linewidth=0.5,
                   label=cls if k == 0 else None)
            bottom += n
    for k in range(len(years) - 1):
        flows = pd.crosstab(classes[years[k]], classes[years[k + 1]])
        left = {a: sum((classes[years[k]] == b).sum() for b in order[:order.index(a)]) for a in order}
        right = {b: sum((classes[years[k + 1]] == a).sum() for a in order[:order.index(b)]) for b in order}
        for a in order:
            for b in order:
                n = flows.at[a, b] if a in flows.index and b in flows.columns else 0
                if n == 0:
                    continue
                x = [k + width / 2, k + 1 - width / 2]
                ax.fill_between(x, [left[a], right[b]], [left[a] + n, right[b] + n],
                                color=colors[b] if a != b else colors[a], alpha=0.35 if a != b else 0.15, linewidth=0)
                left[a] += n
                right[b] += n
    ax.set_xticks(range(len(years)), labels)
    ax.set_ylim(0, total)
    ax.set_ylabel("Buildings")
    if title:
        ax.set_title(title)
    return ax
