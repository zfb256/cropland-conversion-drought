"""Map of the analysis cells, schematic of the response components, and elevation by treatment group."""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import PROC, ROOT

plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
C_T, C_N, C_X = "#2b5c99", "#c2582b", "#c9c9c9"


def groups():
    p = pd.read_parquet(PROC / "grid_panel.parquet", columns=["cell", "lat", "lon", "year", "conv"])
    p = p.dropna(subset=["conv"])
    mx = p.groupby("cell").conv.max()
    first = p[p.conv >= 0.10].groupby("cell").year.min()
    cells = p.groupby("cell")[["lat", "lon"]].first()
    cells["grp"] = np.where(cells.index.isin(first.index), "treated",
                            np.where(mx.reindex(cells.index) < 0.02, "never", "excluded"))
    cells["g"] = first.reindex(cells.index)
    return cells


def panel_a(ax, cells):
    shp = sorted((ROOT / "data" / "hydromlyr" / "0_basin_boundary").glob("*.shp"))
    geom = gpd.GeoSeries([pd.concat([gpd.read_file(s) for s in shp]).to_crs(4326).union_all()])
    from matplotlib.colors import ListedColormap
    from grid import LAT, LON
    img = np.full((LAT.size, LON.size), np.nan)
    code = cells.grp.map({"excluded": 0, "never": 1, "treated": 2})
    img[(cells.index // LON.size).values, (cells.index % LON.size).values] = code.values
    ax.imshow(img, extent=(LON[0] - 0.05, LON[-1] + 0.05, LAT[-1] - 0.05, LAT[0] + 0.05), origin="upper",
              cmap=ListedColormap([C_X, C_N, C_T]), vmin=0, vmax=2, interpolation="nearest")
    geom.boundary.plot(ax=ax, color="0.25", lw=0.5)
    n = cells.grp.value_counts()
    ax.legend(handles=[Patch(color=C_T, label=f"Treated ({n.get('treated', 0)})"),
                       Patch(color=C_N, label=f"Never-treated ({n.get('never', 0)})"),
                       Patch(color=C_X, label=f"Excluded, 2–10% ({n.get('excluded', 0)})")],
              frameon=False, loc="lower right", fontsize=6.5)
    ax.set_aspect(1 / np.cos(np.deg2rad(37)))
    ax.set_xlim(95.5, 119.5)
    ax.set_ylim(32, 42)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("(a) Analysis cells (≥5% cropland in 1990)", loc="left", fontsize=8)


def panel_b(ax):
    m = np.arange(4, 11)
    dry = np.isin(m, [7, 8])
    near = np.isin(m, [6, 9])
    a = np.array([-0.25, -0.35, -0.3, -1.4, -1.6, -0.5, -0.3])
    for x, d, nr in zip(m, dry, near):
        if d:
            ax.axvspan(x - 0.5, x + 0.5, color="#f1c9b4", lw=0)
        elif nr:
            ax.axvspan(x - 0.5, x + 0.5, color="#eeeeee", lw=0)
    ax.bar(m, a, width=0.55, color=np.where(dry, C_N, np.where(near, "#aaaaaa", C_T)))
    bg = a[~dry & ~near].mean()
    dr = a[dry].mean()
    ax.axhline(0, color="0.3", lw=0.6)
    ax.hlines(bg, 3.5, 10.45, color=C_T, ls="--", lw=1)
    ax.hlines(dr, 6.5, 8.5, color=C_N, ls="--", lw=1)
    ax.annotate("", xy=(10.3, bg), xytext=(10.3, 0), arrowprops=dict(arrowstyle="->", color=C_T, lw=1))
    ax.text(10.6, bg / 2 - 0.15, "chronic\ncomponent\n$A^{bg}$", color=C_T, va="center", fontsize=6.5)
    ax.annotate("", xy=(8.75, dr), xytext=(8.75, bg), arrowprops=dict(arrowstyle="->", color=C_N, lw=1))
    ax.text(8.9, (dr + bg) / 2, "drought\namplification\n$A^{dry}-A^{bg}$", color=C_N, va="center", fontsize=6.5)
    ax.set_xticks(m, ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"])
    ax.set_xlim(3.4, 12.2)
    ax.set_ylim(-1.8, 0.15)
    ax.set_ylabel("Standardised anomaly")
    ax.legend(handles=[Patch(color=C_N, label="Drought month (SPEI-3 ≤ −1)"),
                       Patch(color="#aaaaaa", label="Adjacent month (excluded)"),
                       Patch(color=C_T, label="Background month")], frameon=False, loc="upper center", fontsize=6.3, ncol=3,
              bbox_to_anchor=(0.46, -0.1), columnspacing=1.2, handletextpad=0.5)
    ax.set_title("(b) Response components (illustrative)", loc="left", fontsize=8)


def panel_c(ax, cells):
    import xarray as xr
    from prepare_drought import elevation
    e = elevation()
    cells = cells.assign(elev=e.sel(lat=xr.DataArray(cells.lat.values), lon=xr.DataArray(cells.lon.values),
                                    method="nearest").values)
    bins = np.arange(0, 3001, 100)
    for grp, col, lab in [("never", C_N, "Never-treated"), ("treated", C_T, "Treated")]:
        v = cells[cells.grp == grp].elev
        ax.hist(v, bins=bins, color=col, alpha=0.6, density=True, label=f"{lab} (median {np.median(v):.0f} m)")
    ax.set_xlabel("Elevation (m)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=6.5)
    ax.set_title("(c) Elevation of treated and never-treated cells", loc="left", fontsize=8)


def main():
    cells = groups()
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.15, 1], hspace=0.45, wspace=0.35)
    panel_a(fig.add_subplot(gs[0, :]), cells)
    panel_b(fig.add_subplot(gs[1, 0]))
    panel_c(fig.add_subplot(gs[1, 1]), cells)
    out = ROOT / "figures" / "fig1_design.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out, cells.grp.value_counts().to_dict())


if __name__ == "__main__":
    main()
