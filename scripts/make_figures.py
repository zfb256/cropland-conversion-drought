"""Figures 1-6 and S1 of the article, drawn from the input grids and result tables."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from matplotlib import patheffects

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig1_design import panel_b
from grid import LAT, LON, PROC, ROOT
from product_comparison import shares as shares2

FIG, RES = ROOT / "figures", ROOT / "results"
C = {"orig": "#2b5c99", "persist": "#d9822b", "yrcc": "#2a8c6e"}
MK = {"orig": "s", "persist": "o", "yrcc": "D"}
NAME = {"orig": "CLCD, original", "persist": "CLCD, persistent", "yrcc": "YRCC_LPLC, persistent"}
T9 = {"orig": "clcd_orig", "persist": "clcd_persist", "yrcc": "yrcc_persist"}
OUT = [("chronic", "smci50", "SMCI1.0 50 cm"), ("chronic", "smci100", "SMCI1.0 100 cm"), ("chronic", "cci", "ESA CCI surface"),
       ("chronic", "sm", "GLEAM root zone"), ("acute", "smci50", "SMCI1.0 50 cm"), ("acute", "smci100", "SMCI1.0 100 cm"),
       ("acute", "sm", "GLEAM root zone"), ("acute", "pml_etr", "PML transp. share")]
VEG = [("ndvi250", "MODIS NDVI"), ("evi250", "MODIS EVI"), ("lai500", "MODIS LAI"), ("sif", "GOSIF SIF"), ("ndvi", "GIMMS NDVI"),
       ("pml_ec", "PML transpiration"), ("lst", "MODIS LST"), ("ssebop", "SSEBop ET")]
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / name, dpi=330, bbox_inches="tight")  # at least 2244 px for full-width figures
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig((FIG / name).with_suffix(".pdf"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def point(ax, r, y, t):
    ax.plot([r.ci_lo, r.ci_hi], [y, y], color=C[t], lw=1)
    ax.plot(r.est, y, MK[t], color=C[t], mfc=C[t] if r.p < 0.05 else "white", ms=3.6)


def legend(fig, y, keys=("orig", "persist")):
    h = [plt.Line2D([], [], color=C[t], marker=MK[t], ms=4, lw=1, label=NAME[t]) for t in keys]
    fig.legend(handles=h, frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, y))


def fig1():
    """Study area: elevation, catchments and study cells."""
    _, common, _ = shares2()
    cells = np.sort(pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique())
    files = sorted((ROOT / "data/hydromlyr/0_basin_boundary").glob("*.shp"))
    g = gpd.GeoSeries([gpd.read_file(f).to_crs(4326).union_all() for f in files], crs=4326)
    area = gpd.GeoSeries([g.union_all()], crs=4326)
    z = xr.open_dataset(ROOT / "data/cmfd/raw/elev_CMFD_V0200_B-00_fx_010deg.nc").elev.isel(time=0).load()
    x0, y0, x1, y1 = area.total_bounds
    fig, axs = plt.subplots(2, 1, figsize=(8.0, 7.9), gridspec_kw={"hspace": 0.2})
    sub = z.sel(lat=slice(31.5, 42.5), lon=slice(95, 119.5))
    lon, lat = np.meshgrid(sub.lon, sub.lat)
    inside = shapely.contains_xy(area.iloc[0], lon, lat)
    kw = {"cmap": "gist_earth", "vmin": -1200, "vmax": 5000, "shading": "nearest", "rasterized": True}
    axs[0].pcolormesh(sub.lon, sub.lat, sub.where(inside), **kw)
    im = plt.cm.ScalarMappable(plt.Normalize(0, 5000), matplotlib.colors.ListedColormap(plt.get_cmap("gist_earth")(np.linspace(1200 / 6200, 1, 256))))
    g.boundary.plot(ax=axs[0], color="0.35", lw=0.3)
    fig.colorbar(im, ax=axs[0], fraction=0.025, pad=0.015).set_label("Elevation (m)", fontsize=7)
    halo = [patheffects.withStroke(linewidth=1.8, foreground="white")]
    for x, y, n in [(107.4, 41.0, "Hetao Plain"), (109.3, 37.5, "Loess hills"), (108.3, 34.35, "Wei valley"), (111.9, 36.3, "Fen valley"), (105.6, 36.1, "Loess plateaus\nand hills"),
                    (99.6, 34.6, "Upper reaches"), (116.6, 36.6, "Lower reaches")]:
        axs[0].text(x, y, n, fontsize=6.5, ha="center", va="center", path_effects=halo)
    img = np.full((LAT.size, LON.size), np.nan)
    img[cells // LON.size, cells % LON.size] = 0
    img[common // LON.size, common % LON.size] = 1
    col = ["#b9a3cf", "#3f7f93"]
    axs[1].pcolormesh(LON, LAT, img, cmap=matplotlib.colors.ListedColormap(col), vmin=0, vmax=1, shading="nearest", rasterized=True)
    area.boundary.plot(ax=axs[1], color="0.3", lw=0.5)
    axs[1].vlines(np.arange(95, 121, 2), 32, 42, color="0.45", lw=0.5, ls=":")
    axs[1].hlines(np.arange(32, 43, 2), 95, 119, color="0.45", lw=0.5, ls=":")
    n = (common.size, cells.size - common.size)
    axs[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in col[::-1]], [f"Both products ({n[0]} cells)", f"CLCD only ({n[1]} cells)"],
                  fontsize=6.5, loc="upper left", framealpha=0.95, edgecolor="none")
    for ax, s in zip(axs, ("(a) Elevation and catchments", "(b) Study cells")):
        ax.set_aspect(1 / np.cos(np.deg2rad(37)))
        ax.set(xlim=(x0 - 0.3, x1 + 0.3), ylim=(31.9, 42.1), xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        ax.set_title(s, loc="left", fontsize=8)
    fig.canvas.draw()
    b0, b1 = axs[0].get_position(), axs[1].get_position()
    axs[1].set_position([b0.x0, b1.y0 + (b1.height - b0.height) / 2, b0.width, b0.height])
    ins = axs[0].inset_axes([0.0, 0.66, 0.25, 0.34])
    c = z.coarsen(lat=2, lon=2).mean()
    ins.pcolormesh(c.lon, c.lat, c, **kw)
    ins.set_facecolor("#dfe9f0")
    area.plot(ax=ins, color="#c0392b", alpha=0.75)
    ins.set_aspect("auto")
    ins.set(xticks=[], yticks=[], xlim=(70, 140), ylim=(15, 55), xlabel="", ylabel="")
    for s in ins.spines.values():
        s.set(visible=True, lw=0.5)
    save(fig, "fig1_study_area.png")


def fig2():
    _, _, s = shares2()
    geom = gpd.GeoSeries([pd.concat([gpd.read_file(f) for f in sorted((ROOT / "data/hydromlyr/0_basin_boundary").glob("*.shp"))])
                         .to_crs(4326).union_all()])
    q = s[s.year == 2018].set_index("cell")
    fig = plt.figure(figsize=(7.2, 5.2))
    top = fig.add_gridspec(1, 2, top=0.96, bottom=0.55, wspace=0.14, left=0.07, right=0.9)
    low = fig.add_gridspec(1, 3, top=0.40, bottom=0.08, wspace=0.42, left=0.07, right=0.98, width_ratios=[1, 1, 1.15])
    for k, (v, t) in enumerate([("clcd_persist", "(a) CLCD, persistent share, 2018"), ("yrcc_persist", "(b) YRCC_LPLC, persistent share, 2018")]):
        ax = fig.add_subplot(top[k])
        img = np.full((LAT.size, LON.size), np.nan)
        img[q.index // LON.size, q.index % LON.size] = 100 * q[v]
        im = ax.imshow(img, extent=(LON[0] - 0.05, LON[-1] + 0.05, LAT[-1] - 0.05, LAT[0] + 0.05), origin="upper",
                       interpolation="nearest", cmap="YlOrBr", vmin=0, vmax=40)
        geom.boundary.plot(ax=ax, color="0.3", lw=0.4)
        ax.set_aspect(1 / np.cos(np.deg2rad(37)))
        ax.set(xlim=(100, 115), ylim=(33, 41.5), xlabel="Longitude (°E)", ylabel="Latitude (°N)" if k == 0 else "")
        ax.set_title(t, loc="left", fontsize=8)
    fig.colorbar(im, cax=fig.add_axes([0.915, 0.6, 0.013, 0.3]), extend="max").set_label("% of cell", fontsize=7)
    m = s.groupby("year")[list(T9.values())].mean() * 100
    ax = fig.add_subplot(low[0])
    for k, c in T9.items():
        ax.plot(m.index, m[c], color=C[k], lw=1.4, label=NAME[k])
    ax.axvline(1999, color="0.6", lw=0.7, ls="--")
    ax.set(ylabel="Mean share (% of cell)", xlabel="Year", ylim=(0, 20), xlim=(1990, 2018.5))
    for k, yy in (("orig", 10.6), ("persist", 2.6), ("yrcc", 18.0)):
        ax.text(2018, yy, NAME[k].replace(", persistent", ",\npersistent") if k == "persist" else NAME[k], color=C[k], fontsize=6.2, ha="right", va="bottom")
    ax.set_title("(c) Converted share", loc="left", fontsize=8)
    ax, d = fig.add_subplot(low[1]), m.diff().loc[1992:2018]
    for k, o in (("persist", -0.2), ("yrcc", 0.2)):
        ax.bar(d.index + o, d[T9[k]], width=0.4, color=C[k])
    ax.axvline(1999, color="0.6", lw=0.7, ls="--")
    ax.set(ylabel="Newly converted (% of cell)", xlabel="Year of onset")
    ax.set_title("(d) Timing", loc="left", fontsize=8)
    ax = fig.add_subplot(low[2])
    r = pd.read_csv(RES / "product_disagreement_recovery.csv")
    r = r[(r.months == "bg") & (r.quantity == "recovery")].set_index(["truth", "used", "adjust"])
    spec = [("year", "Year effects"), ("region2", "Region-year\n(main)"), ("region2 + cell trends", "+ cell trends"), ("first differences", "First diff.")]
    pairs = [("yrcc_persist", "clcd_persist", "persist", "YRCC_LPLC → CLCD, persistent"), ("clcd_persist", "yrcc_persist", "yrcc", "CLCD, persistent → YRCC_LPLC"),
             ("yrcc_persist", "clcd_orig", "orig", "YRCC_LPLC → CLCD, original")]
    for (tr, us, k, n), o in zip(pairs, (0.24, 0, -0.24)):
        for i, (a, _) in enumerate(spec):
            x = r.loc[(tr, us, a)]
            ax.plot([100 * x.ci_lo, 100 * x.ci_hi], [3 - i + o] * 2, color=C[k], lw=1)
            ax.plot(100 * x.est, 3 - i + o, MK[k], color=C[k], mfc=C[k] if x.p < 0.05 else "white", ms=3.6, label=n if i == 0 else None)
    ax.axvline(0, color="0.4", lw=0.7)
    ax.axvline(100, color="0.6", lw=0.7, ls="--")
    ax.set_yticks(range(4), [n for _, n in spec][::-1], fontsize=6.3)
    ax.set(xlabel="Share of a true effect recovered (%)", xlim=(-62, 105), ylim=(-0.5, 3.5))
    h, n = ax.get_legend_handles_labels()
    fig.legend([plt.Line2D([], [], ls="")] + h, ["(e) assumed correct → used:"] + n, frameon=False, fontsize=6.5, ncol=4, loc="upper center",
               bbox_to_anchor=(0.52, -0.015), handletextpad=0.3, columnspacing=1.2)
    ax.set_title("(e) Recovery", loc="left", fontsize=8)
    save(fig, "fig2_treatment.png")
    for k in ("persist", "yrcc"):
        x = m[T9[k]]
        print(k, "stock 2018", round(x[2018], 2), "onset 1998-2005:", round((x[2005] - x[1997]) / x[2018], 3), "onset by 2001:", round(x[2001] / x[2018], 3),
              "by 1998:", round(x[1998] / x[2018], 3))


def fig3():
    d = pd.read_csv(RES / "landcover_check.csv", index_col=0)
    g = ["persist", "reversing", "stable"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.58, "width_ratios": [1.3, 1, 1.15]})
    ax, b = axs[0], np.zeros(3)
    lab = ["Persistent", "Reversing", "Stable\ncropland"]
    for k, n, c in [("crop", "Cropland", "#e3c567"), ("grass", "Grassland", "#9ccb86"), ("tree", "Tree cover", "#2f7d4f")]:
        v = 100 * d.loc[g, f"wc2021_{k}"].values
        ax.bar(lab, v, bottom=b, color=c, label=n, width=0.65, edgecolor="white", lw=0.5)
        b = b + v
    ax.bar(lab, 100 - b, bottom=b, color="0.8", label="Other", width=0.65, edgecolor="white", lw=0.5)
    ax.set(ylabel="Points (%)")
    ax.tick_params(axis="x", labelsize=6.3)
    ax.legend(frameon=False, fontsize=6.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("(a) WorldCover, 2021", loc="left", fontsize=8)
    ax, y = axs[1], [2000, 2005, 2010, 2015, 2021]
    for k, n, c, m in [("persist, onset 2005-2012", "Persistent, onset 2005–2012", C["persist"], "o"),
                       ("persist, onset 2013-2021", "Persistent, onset 2013–2021", "#8a4b12", "^"),
                       ("reversing", "Reversing", C["orig"], "s"), ("stable", "Stable cropland", "0.5", "D")]:
        ax.plot(y, [100 * d.loc[k, f"fcs{t}_veg"] for t in y], m + "-", color=c, ms=3.5, lw=1.2, label=n)
    ax.set(ylabel="Forest, shrub or grassland (%)", ylim=(0, 100), xticks=[2000, 2010, 2021])
    ax.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("(b) GLC_FCS30D", loc="left", fontsize=8)
    ax, t = axs[2], pd.read_csv(RES / "landcover_timing.csv")
    t = t[~t.term.isin(["after", "pretrend"])]
    x = t.term.astype(int)
    ax.axhline(0, color="0.4", lw=0.7)
    ax.axvline(0, color="0.6", lw=0.7, ls="--")
    ax.fill_between(x, t.ci_lo, t.ci_hi, color=C["persist"], alpha=0.25, lw=0)
    ax.plot(x, t.est, "o-", color=C["persist"], ms=3, lw=1.2)
    ax.set(xlabel="Years relative to mapped onset", ylabel="NDVI relative to stable cropland")
    ax.set_title("(c) MODIS NDVI, persistent points", loc="left", fontsize=8)
    save(fig, "fig3_independent.png")


def fig4():
    f = pd.read_csv(RES / "definition_differences_diffveg.csv")
    f = f[(f.months == "bg") & (f["sample"] == "all cells")].set_index(["term", "var"])
    g = pd.read_csv(RES / "product_comparison_veg.csv")
    g = g[(g["sample"] == "all cells") & (g.adjust == "region2")].set_index(["term", "var"])
    v = pd.read_csv(RES / "product_comparison_trends.csv")
    v = v[v.term == "c"].set_index(["treatment", "var", "variant"])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 4.1), gridspec_kw={"wspace": 0.12})
    for ax, d, ks, t in [(axs[0], f, {"orig": "orig", "persist": "persist"}, "(a) CLCD, two definitions"),
                         (axs[1], g, {"persist": T9["persist"], "yrcc": T9["yrcc"]}, "(b) Two products")]:
        for i, (k, _) in enumerate(VEG):
            for (tr, n), o in zip(ks.items(), (0.17, -0.17)):
                point(ax, d.loc[(n, k)], len(VEG) - 1 - i + o, tr)
        ax.axvline(0, color="0.4", lw=0.7)
        ax.set_yticks(range(len(VEG)), [n for _, n in VEG][::-1] if ax is axs[0] else [], fontsize=6.8)
        ax.set_title(t, loc="left", fontsize=8)
    ax = axs[2]
    y, ticks = 0, []
    for k, n in [("sif", "SIF"), ("lai500", "LAI"), ("evi250", "EVI"), ("ndvi250", "NDVI")]:
        for var, vn in [("lead test", "with lead"), ("first differences", "first diff."), ("cell trends", "cell trends"), ("baseline", "main")]:
            for tr, o in (("orig", 0.26), ("persist", 0), ("yrcc", -0.26)):
                point(ax, v.loc[(T9[tr], k, var)], y + o, tr)
            ticks.append((y, f"{n}, {vn}"))
            y += 1
        y += 0.6
    ax.axvline(0, color="0.4", lw=0.7)
    ax.yaxis.tick_right()
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=6.3)
    ax.set_title("(c) Trend specifications", loc="left", fontsize=8)
    fig.supxlabel("Effect per 10 pp of converted share (standardised anomaly)", fontsize=7.5, y=0.0)
    legend(fig, -0.02, ("orig", "persist", "yrcc"))
    save(fig, "fig4_vegetation.png")


def fig5():
    s = pd.read_csv(RES / "definitions_designs_spec.csv").set_index(["component", "var", "controls", "adjust", "baseline", "treatment"])
    cols = [("all", "year", "Conventional: all controls,\nyear effects"),
            ("notyet", "region", "Within region: later-converted\ncontrols, region-year effects")]
    fig, axs = plt.subplots(2, 2, figsize=(6.0, 5.4), sharex="row", gridspec_kw={"wspace": 0.08, "hspace": 0.3})
    for i, (comp, title) in enumerate([("chronic", "(a) Chronic component"), ("acute", "(b) Drought amplification")]):
        o = [(v, n) for c, v, n in OUT if c == comp]
        for j, (ct, ad, head) in enumerate(cols):
            ax = axs[i, j]
            for a, (v, _) in enumerate(o):
                for b, bl in enumerate(["moving", "fixed"]):
                    for tr, off in (("orig", 0.17), ("persist", -0.17)):
                        point(ax, s.loc[(comp, v, ct, ad, bl, tr)], 2.8 * (3 - a) + (0.5 - b) * 1.1 + off, tr)
            ax.axvline(0, color="0.4", lw=0.7)
            if j:
                ax.set_yticks([])
            else:
                ax.set_yticks([2.8 * (3 - a) + d for a in range(4) for d in (0.55, -0.55)],
                              [f"{n}, {b}" for _, n in o for b in ("moving", "fixed")], fontsize=6.3)
            if i == 0:
                ax.set_title(head, fontsize=7.2, pad=16)
            if j == 0:
                ax.text(-0.02, 1.02, title, transform=ax.transAxes, fontsize=8)
    fig.supxlabel("Effect on converted cells (standardised anomaly)", fontsize=7.5, y=0.04)
    legend(fig, 0.035)
    save(fig, "fig5_binary.png")


def fig6():
    m = pd.read_csv(RES / "definitions_continuous_main.csv").assign(k=lambda d: d["sample"] + d.adjust)
    t = pd.read_csv(RES / "definitions_designs_trends.csv")
    t = t[t.term == "c"].assign(k=lambda d: d.variant)
    r = pd.read_csv(RES / "product_comparison_soil.csv").assign(k=lambda d: d["sample"] + d.adjust)
    r = r.assign(treatment=r.term.map({v: k for k, v in T9.items()})).dropna(subset=["treatment"])
    two, pr = (("orig", 0.17), ("persist", -0.17)), (("persist", 0.17), ("yrcc", -0.17))
    cols = [(m, "all cellsyear", "Year\neffects", two), (m, "all cellsregion2", "Region-year\n(main)", two),
            (t, "cell trends", "Region-year,\ncell trends", two), (t, "first differences", "Region-year,\nfirst diff.", two),
            (r, "all cellsyear", "Year\neffects", pr), (r, "all cellsregion2", "Region-year\n(main)", pr)]
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 3.9), sharex=True, gridspec_kw={"wspace": 0.1})
    ys = [8.6, 7.6, 6.6, 5.6, 3, 2, 1, 0]
    for ax, (d, k, head, tt) in zip(axs, cols):
        q = d[d.k == k].set_index(["component", "var", "treatment"])
        for (c, v, _), y in zip(OUT, ys):
            for tr, o in tt:
                point(ax, q.loc[(c, v, tr)], y + o, tr)
        ax.axvline(0, color="0.4", lw=0.7)
        ax.set_yticks(ys if ax is axs[0] else [], [n for _, _, n in OUT] if ax is axs[0] else [], fontsize=6.8)
        ax.set_ylim(-0.6, 9.9)
        ax.set_title(head, fontsize=7)
        ax.tick_params(axis="x", labelsize=6.5)
    for lab, y in (("Chronic", 9.45), ("Drought amplification", 3.85)):
        axs[0].text(-0.05, y, lab, fontsize=7, weight="bold", ha="right", transform=axs[0].get_yaxis_transform())
    fig.text(0.385, 1.0, "(a) CLCD, two definitions, 2002–2021", fontsize=8, ha="center")
    fig.text(0.77, 1.0, "(b) Two products, 2002–2018", fontsize=8, ha="center")
    fig.supxlabel("Effect per 10 pp of converted share (standardised anomaly)", fontsize=7.5, y=0.0)
    legend(fig, -0.01, ("orig", "persist", "yrcc"))
    save(fig, "fig6_continuous.png")


def fig_si():
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    panel_b(ax)
    ax.set_title("", loc="left")
    ax.set_title("")
    save(fig, "figS1_components.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig_si):
        f()
    print("ok")
