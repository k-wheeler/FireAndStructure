"""Read HISDAC-US Version 2 grids (Ahn et al. 2024) for an area.

The rasters are 250 m cells in USA Contiguous Albers (ESRI:102039), one file per
year, named like ``Data/hisdac/2020_BUPL.tif``. ``BUPL`` is the number of
buildings (built-up property locations) in each cell.
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.mask import mask
from rasterio.transform import from_bounds


def clip_hisdac(area, years, layer="BUPL", hisdac_dir=Path("Data/hisdac")):
    """Clip one HISDAC layer to an area for several years.

    area: GeoDataFrame or GeoSeries of polygons (any CRS).
    Returns (grids, extent, crs):
      grids: {year: 2-D float array}, NaN outside the area
      extent: (left, right, bottom, top) for matplotlib's imshow
      crs: the rasters' CRS, for reprojecting overlays
    """
    grids = {}
    extent = crs = None
    for year in years:
        with rasterio.open(Path(hisdac_dir) / f"{year}_{layer}.tif") as src:
            shapes = area.to_crs(src.crs).geometry
            data, transform = mask(src, shapes, crop=True, filled=False)
            grids[year] = np.ma.filled(data[0].astype(float), np.nan)
            if extent is None:
                rows, cols = grids[year].shape
                left, top = transform * (0, 0)
                right, bottom = transform * (cols, rows)
                extent, crs = (left, right, bottom, top), src.crs
    return grids, extent, crs


def cells_in(area, grid, extent, crs):
    """True for the cells of a clipped grid whose center falls inside an area.

    area: GeoDataFrame or GeoSeries of polygons (any CRS).
    grid, extent, crs: one grid from clip_hisdac and the extent and CRS it returned.
    A cell on the area's edge goes entirely to the side its center is on.
    """
    rows, cols = grid.shape
    left, right, bottom, top = extent
    transform = from_bounds(left, bottom, right, top, cols, rows)
    shapes = [(geom, 1) for geom in area.to_crs(crs).geometry if geom is not None and not geom.is_empty]
    burned = rasterize(shapes, out_shape=(rows, cols), transform=transform, fill=0, dtype="uint8")
    return burned.astype(bool)


def share_of_cells(raster_path, keep, grid, extent, crs):
    """Share of each grid cell's area where a finer raster meets a condition.

    raster_path: a raster finer than the grid (e.g. 30 m Wildfire Hazard Potential).
    keep: function of the raster's values returning a boolean array (e.g. ``lambda v: v > 339``).
    grid, extent, crs: one grid from clip_hisdac and the extent and CRS it returned.
    Returns a float array shaped like the grid: 0 to 1, NaN where the raster has no data.
    Pixels with nodata are left out of the average, so the share is of the cell's area with data.
    """
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds as window_from_bounds

    rows, cols = grid.shape
    left, right, bottom, top = extent
    dst_transform = from_bounds(left, bottom, right, top, cols, rows)
    with rasterio.open(raster_path) as src:
        # Read only the part of the raster around the grid, with a margin of one grid cell
        margin = max((right - left) / cols, (top - bottom) / rows)
        bounds = transform_bounds(crs, src.crs, left - margin, bottom - margin, right + margin, top + margin)
        window = window_from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        values = src.read(1, window=window, masked=True, boundless=True)
        src_transform, src_crs = src.window_transform(window), src.crs
    flags = np.where(np.ma.getmaskarray(values), np.nan, keep(values.filled(0)).astype("float32"))
    share = np.full((rows, cols), np.nan, dtype="float32")
    reproject(flags, share, src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=dst_transform, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
    return share


def plot_cell_maps(grids, extent, in_high, outline, labels, cbar_label, suptitle=None,
                   nrows=1, ncols=None, figsize=(12, 7.5), empty="#f2f2f2", titles=None, inset=None,
                   mosaic=None, mosaic_kw=None, title_size=None, frame=True, fills=None, panel_letters=False,
                   colorbar_boxes=None, label_size=None):
    """One map per grid of building counts per cell, with two color scales split by a risk mask.

    grids: {name: 2-D array of counts}, NaN outside the area. Each becomes one map, titled by its name
        unless titles gives a title for it.
    in_high: boolean array, True for cells in the high risk area. Those cells are drawn yellow to orange to
        red and the rest gray, both on one log scale shared by all the maps. Cells with 0 are drawn `empty`.
    outline: GeoDataFrame drawn as a black outline (in the grids' CRS), or a list of them; a list item can also
        be (GeoDataFrame, style dict), e.g. (area, {"linestyle": "--"}), to draw it differently.
    labels: (label for the high risk scale, label for the other scale), shown on the colorbars.
    cbar_label: what the numbers are, e.g. "buildings per 250 m cell".
    inset: optional zoomed view drawn inside each map, a dict with
        bounds: (xmin, ymin, xmax, ymax) of the area to zoom to, in the grids' CRS;
        outline: drawn as the inset's outline, in the same forms as `outline` above, optional;
        loc: [x0, y0, width, height] of the inset in axes fractions (default lower right);
        label: small title above the inset (below it for an inset below the map), optional; a dict {name: label} labels only those maps' insets;
        extend_x: widen each map to the right by this fraction of the grid's width, to make room for an
            inset placed beside the area instead of over it (default 0);
        extend_y: likewise, extend each map downward by this fraction of the grid's height, for an inset below;
        connect: "below" or "side", where the one line from the box on the map meets the inset
            (default "below" when extend_y is set, else "side").
        To give maps different insets, pass {name: inset dict} instead (maps not named get no inset).
        The inset shows the same cells with the same colors, and a box on the map marks the zoomed area.
    mosaic: optional layout instead of a grid, as for plt.subplot_mosaic: a list of rows of grid names,
        e.g. [["1990-2020", "1990-2000"], ["1990-2020", "2000-2010"]] for one big map beside a column of
        small ones. mosaic_kw: extra arguments for subplot_mosaic (e.g. width_ratios).
    title_size: {name: font size} for map titles, optional.
    frame: False hides the box around each map (insets keep theirs).
    fills: optional list of (GeoDataFrame, style dict) drawn as filled areas under the cells, on the maps and
        insets, e.g. [(lake, {"color": "#cfe3f3"})] (blank the grid cells there so the fill shows).
    panel_letters: True puts a bold a), b), c), ... before each map's title, in the order of grids.
    colorbar_boxes: optional {"map": name, "boxes": [[x0, y0, w, h], [x0, y0, w, h]]}: horizontal colorbars
        in those boxes (axes fractions of that map), for the high risk and the other scale, instead of
        vertical colorbars beside the maps. cbar_label is then written once, above the first.
    label_size: font size for inset labels and colorbar text (default: matplotlib's).
    Returns the figure, with fig.map_axes and fig.inset_axes: {name: axes}, for adding labels afterwards.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, LogNorm

    ncols = ncols or int(np.ceil(len(grids) / nrows))
    vmax = max(np.nanmax(g) for g in grids.values())
    norm = LogNorm(vmin=1, vmax=vmax)
    # The light ends of each ramp are cut, so cells with 1-2 buildings still stand out from the empty cells
    scales = {
        labels[0]: ListedColormap(plt.get_cmap("YlOrRd")(np.linspace(0.2, 1, 256))),
        labels[1]: ListedColormap(plt.get_cmap("Greys")(np.linspace(0.3, 0.9, 256))),
    }
    if mosaic is not None:
        fig, axd = plt.subplot_mosaic(mosaic, figsize=figsize, layout="constrained", **(mosaic_kw or {}))
        axes = np.array([axd[name] for name in grids], dtype=object)
    else:
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True, squeeze=False)
        for ax in axes.flat[len(grids):]:
            ax.set_visible(False)
    def draw(ax, grid, edge):
        for gdf, style in fills or []:
            gdf.plot(ax=ax, **({"linewidth": 0} | style))
        ax.imshow(np.where(grid == 0, 1.0, np.nan), extent=extent, cmap=ListedColormap([empty]), interpolation="nearest")
        images = {}
        for (label, cmap), inside in zip(scales.items(), [in_high, ~in_high]):
            shown = np.where(inside & (grid > 0), grid, np.nan)
            images[label] = ax.imshow(shown, extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        if edge is not None:
            for item in (edge if isinstance(edge, (list, tuple)) else [edge]):
                gdf, style = item if isinstance(item, tuple) else (item, {})
                gdf.boundary.plot(ax=ax, **({"color": "black", "linewidth": 0.5} | style))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
        return images

    fig.map_axes, fig.inset_axes = {}, {}
    for k, (ax, (name, grid)) in enumerate(zip(axes.flat, grids.items())):
        fig.map_axes[name] = ax
        images = draw(ax, grid, outline)
        if not frame:
            ax.set_frame_on(False)
        ax.set_title((titles or {}).get(name, name), fontsize=(title_size or {}).get(name))
        if panel_letters:
            ax.set_title("abcdefghijklmnopqrstuvwxyz"[k] + ")", loc="left", fontweight="bold",
                         fontsize=(title_size or {}).get(name))
        this_inset = inset.get(name) if inset and "bounds" not in inset else inset
        if this_inset and (this_inset.get("extend_x") or this_inset.get("extend_y")):
            left, right, bottom, top = extent
            ax.set_xlim(left, right + this_inset.get("extend_x", 0) * (right - left))
            ax.set_ylim(bottom - this_inset.get("extend_y", 0) * (top - bottom), top)
            ax.set_aspect("equal")
        if this_inset:
            inset_ = this_inset
            iax = ax.inset_axes(inset_.get("loc", [0.6, 0.02, 0.38, 0.5]))
            fig.inset_axes[name] = iax
            iax.set_facecolor("white")
            draw(iax, grid, inset_.get("outline"))
            xmin, ymin, xmax, ymax = inset_["bounds"]
            iax.set_xlim(xmin, xmax); iax.set_ylim(ymin, ymax)
            iax.set_aspect("equal")
            for spine in iax.spines.values():
                spine.set_linewidth(0.8)
            label = inset_.get("label")
            label = label.get(name) if isinstance(label, dict) else label
            below = inset_.get("connect", "below" if inset_.get("extend_y") else "side") == "below"
            if label and below:   # under the inset, so the connecting line doesn't cross it
                iax.set_xlabel(label, fontsize=label_size or 8, labelpad=2)
            elif label:
                iax.set_title(label, fontsize=label_size or 8, pad=2)
            # A box on the map around the zoomed area, and one line from the box to the inset: from the box's
            # bottom edge to the inset's top when the inset is below the map, otherwise from side to side
            from matplotlib.patches import ConnectionPatch
            ax.indicate_inset((xmin, ymin, xmax - xmin, ymax - ymin), edgecolor="black", linewidth=0.8, alpha=0.8)
            ax.add_artist(ConnectionPatch(
                xyA=(0.5, 1) if below else (0, 0.5), coordsA=iax.transAxes,
                xyB=((xmin + xmax) / 2, ymin) if below else (xmax, (ymin + ymax) / 2), coordsB=ax.transData,
                arrowstyle="-", color="black", linewidth=0.8, alpha=0.8))

    # Round ticks, plus the maximum; a round tick too close to the maximum is dropped so the labels don't overlap
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if t * 1.3 < vmax] + [int(vmax)]
    if colorbar_boxes:
        host = fig.map_axes[colorbar_boxes["map"]]
        # Short colorbars: keep round ticks farther from the maximum so the labels don't run together
        ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if t * 1.8 < vmax] + [int(vmax)]
        for k, ((label, im), box) in enumerate(zip(images.items(), colorbar_boxes["boxes"])):
            cax = host.inset_axes(box)
            cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
            cbar.minorticks_off()
            cbar.set_ticks(ticks, labels=[str(t) for t in ticks])
            cbar.ax.tick_params(labelsize=label_size, length=2, pad=1)
            heading = f"{cbar_label[0].upper()}{cbar_label[1:]} (log scale)\n" if k == 0 else ""
            cbar.ax.set_title(heading + label, fontsize=label_size, pad=2, loc="left")
        images = {}
    for label, im in reversed(images.items()):   # constrained layout puts the first colorbar farthest out
        cbar = fig.colorbar(im, ax=list(axes.flat), shrink=0.8 if nrows == 1 and mosaic is None else 0.45,
                            aspect=15, pad=0.01)
        cbar.minorticks_off()
        cbar.set_ticks(ticks, labels=[str(t) for t in ticks])
        cbar.set_label(f"{label}\n{cbar_label} (log scale)", fontsize=9)
    if suptitle:
        fig.suptitle(suptitle)
    return fig


def zone_totals(grids, in_high, zones=("high", "outside")):
    """Buildings per year in all cells, high risk cells and the rest, plus the high risk share.

    grids: {year: 2-D array of counts}; in_high: boolean array of high risk cells.
    Returns a DataFrame indexed by year.
    """
    import pandas as pd

    rows = {}
    for year, grid in grids.items():
        v = np.nan_to_num(grid)
        rows[year] = {"all": v.sum(), zones[0]: v[in_high].sum(), zones[1]: v[~in_high].sum()}
    out = pd.DataFrame(rows).T.astype(int)
    out[f"share {zones[0]}"] = (out[zones[0]] / out["all"]).round(2)
    return out


def added_by_period(grids, in_high, zones=("high", "outside")):
    """Buildings added between consecutive years, and between the first and last year.

    For each period and zone: buildings added, and the share that went into cells with no buildings at
    the start of the period. Returns (table, added) where added is {"y0-y1": 2-D array of buildings added}.
    """
    import pandas as pd

    years = list(grids)
    periods = list(zip(years[:-1], years[1:])) + ([(years[0], years[-1])] if len(years) > 2 else [])
    added, rows = {}, {}
    for a, b in periods:
        d = grids[b] - grids[a]
        added[f"{a}-{b}"] = d
        d0, was_built = np.nan_to_num(d), grids[a] > 0
        row = {}
        for zone, inside in zip(zones, [in_high, ~in_high]):
            row[(zone, "added")] = int(d0[inside].sum())
            row[(zone, "share into empty cells")] = round(d0[inside & ~was_built].sum() / max(d0[inside].sum(), 1), 2)
        row[("all", "added")] = int(d0.sum())
        row[("all", f"share in {zones[0]}")] = round(d0[in_high].sum() / max(d0.sum(), 1), 2)
        rows[f"{a}-{b}"] = row
    table = pd.DataFrame(rows).T
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    table = table.astype({col: int for col in table.columns if col[1] == "added"})
    return table, added


def cell_index(points, grid, extent, crs):
    """Row and column of the grid cell each point falls in.

    points: GeoSeries of points (any CRS). grid, extent, crs: one grid from clip_hisdac and its extent and CRS.
    Returns (row, col, inside): integer arrays, and a boolean array that is False for points outside the grid
    (their row and col are not valid indexes).
    """
    from rasterio.transform import rowcol

    rows, cols = grid.shape
    left, right, bottom, top = extent
    pts = points.to_crs(crs)
    row, col = rowcol(from_bounds(left, bottom, right, top, cols, rows), pts.x.to_numpy(), pts.y.to_numpy())
    row, col = np.asarray(row), np.asarray(col)
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    return row, col, inside


def add_scale_bar(ax, length_m, xy, label=None, fontsize=None, linewidth=1.5):
    """A scale bar of length_m (in the map's units, meters) starting at xy (axes fractions), with its label above.

    For maps in a projected CRS in meters with equal aspect, like the HISDAC grids.
    """
    x0, y0 = ax.transLimits.inverted().transform(xy)
    ax.plot([x0, x0 + length_m], [y0, y0], color="black", linewidth=linewidth, solid_capstyle="butt", zorder=5)
    for x in (x0, x0 + length_m):
        ax.plot([x, x], [y0, y0 + length_m * 0.04], color="black", linewidth=linewidth * 0.6, zorder=5)
    ax.text(x0 + length_m / 2, y0 + length_m * 0.07, label or f"{length_m / 1000:g} km", ha="center", va="bottom",
            fontsize=fontsize, zorder=5)
