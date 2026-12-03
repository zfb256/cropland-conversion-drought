"""Persistent minus original definition: paired slope differences and checks at the sampled points."""
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions_continuous
from bootstrap_att import COMMON, OUTCOMES
from grid import LAT, LON, PROC, ROOT
from landcover_check import N, SRC
from robustness import covariates
from estimators import PANELS, continuous_data, jack, summ, use
from definitions_continuous import UP, VEG, panel_data, shares, slopes

RES = ROOT / "results"
definitions_continuous.TREAT = ["orig", "persist"]  # slopes() and panel_data() then handle these two definitions only


def save(rows, name):
    pd.DataFrame(rows).to_csv(RES / f"definition_differences_{name}.csv", index=False, float_format="%.5g")
    print(name, "written", len(rows), flush=True)


def pair(d):
    s = slopes(d, 2.0)
    return np.r_[s, s[1] - s[0]]


def rows_for(d0, cov, extra):
    out = []
    for sample in ("all cells", UP):
        d = (d0 if sample == "all cells" else d0[d0.cell.map(cov["elev"]) >= 1000]).reset_index(drop=True)
        e, se, n = jack(d, pair)
        out += [summ(e[j], se[j], n, extra | {"sample": sample, "term": t}, 0.1) for j, t in enumerate(["orig", "persist", "difference"])]
    print(extra, flush=True)
    return out


def sec_diffveg():
    _, _, s = shares()
    cov = covariates()
    cols = ["cell", "block", "year", "lat", "lon", "conv", "n_bg", "n_dry"] + sorted({f"{x}_bg" for x in COMMON + VEG} | {f"{x}_dry" for x in VEG})
    p = pd.read_parquet(PROC / PANELS["fixed"], columns=cols).dropna(subset=["conv"] + [f"{x}_bg" for x in COMMON])
    p = p[p.year.between(2002, 2021)].merge(s[["cell", "year", "orig", "persist"]], on=["cell", "year"])
    rows = []
    for v in VEG:
        for part in ("bg", "dry"):
            rows += rows_for(panel_data(p, v, part), cov, {"var": v, "months": part})
    save(rows, "diffveg")


def sec_diffsoil():
    use(PANELS["fixed"])
    _, _, s = shares()
    cov = covariates()
    rows = []
    for k, v in [(k, v) for k, vs in OUTCOMES.items() for v in vs] + [("chronic", "sms"), ("acute", "sms")]:
        d0 = continuous_data(k, v)
        d0 = d0[d0.year <= 2021].merge(s[["cell", "year", "orig", "persist"]], on=["cell", "year"])
        rows += rows_for(d0, cov, {"component": k, "var": v})
    save(rows, "diffsoil")


def sec_stock():
    rng = np.random.default_rng([2026, zlib.crc32(b"landcover_check")])  # same 60,000 points as landcover_check.py
    cells = np.sort(pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique())
    pick = rng.choice(cells, N)
    lat = LAT[pick // LON.size] + rng.uniform(-0.05, 0.05, N)
    lon = LON[pick % LON.size] + rng.uniform(-0.05, 0.05, N)
    a = {}
    for y in (1990, 1999, 2021):
        with rasterio.open(SRC / f"CLCD_{y}_yrb.tif") as r:
            px, py = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(lon, lat)
            o = np.lexsort(((px // 15360), (py // 15360)))
            v = np.zeros(N, np.uint8)
            v[o] = [x[0] for x in r.sample(zip(px[o], py[o]))]
            a[y] = v
    c = {y: (a[1990] == 1) & (a[y] >= 2) & (a[y] <= 4) for y in (1999, 2021)}
    t = c[2021]
    q = (c[1999] & t).sum() / t.sum()
    save([{"points": N, "converted_1999": c[1999].sum(), "converted_2021": t.sum(), "both": (c[1999] & t).sum(), "share_of_2021_converted_in_1999": q,
           "share_of_1999_still_converted_2021": (c[1999] & t).sum() / c[1999].sum(), "stock_ratio": c[1999].sum() / t.sum(),
           "forest_2021": (a[2021][t] == 2).mean(), "shrub_2021": (a[2021][t] == 3).mean(), "grass_2021": (a[2021][t] == 4).mean()}], "stock")


def sec_reversing():
    d = pd.read_csv(RES / "landcover_points_lc.csv")
    veg = d.clcd2021.between(2, 4)
    rows = []
    for g, m in {"persist": d.group == "persist", "reversing": d.group == "reversing", "reversing, vegetation in CLCD 2021": (d.group == "reversing") & veg,
                 "reversing, not vegetation in CLCD 2021": (d.group == "reversing") & ~veg}.items():
        x = d[m]
        rows.append({"group": g, "n": len(x), "wc_veg": x.wc2021.isin([10, 20, 30]).mean(), "wc_crop": (x.wc2021 == 40).mean(),
                     "fcs2000_veg": x.fcs2000.between(51, 130).mean(), "fcs2021_veg": x.fcs2021.between(51, 130).mean()})
    save(rows, "reversing")


def sec_fcstiming():
    d, lc = pd.read_csv(RES / "landcover_points_ndvi.csv"), pd.read_csv(RES / "landcover_points_lc.csv")
    assert (d.cell == lc.cell).all() and (d.group == lc.group).all() and (d.lat - lc.lat).abs().max() < 1e-4 and (d.lon - lc.lon).abs().max() < 1e-4
    d[["fcs2000", "fcs2021"]] = lc[["fcs2000", "fcs2021"]]
    d["region"] = np.floor((d.lat - 32) / 2).astype(int) * 100 + np.floor((d.lon - 95) / 2).astype(int)
    d["block"] = np.floor(d.lat).astype(int) * 1000 + np.floor(d.lon).astype(int)
    d["both"] = d.fcs2000.between(10, 20) & d.fcs2021.between(51, 130)
    d["pid"] = np.arange(len(d))
    m = d.melt(["pid", "block", "region", "group", "onset", "both"], [f"n{y}" for y in range(2000, 2022)], "year", "v").dropna(subset=["v"])
    m["year"] = m.year.str[1:].astype(int)

    def stat(s):
        ref = s[s.group == "stable"].groupby(["region", "year"]).v.agg(["mean", "size"])
        x = s[s.group == "persist"].merge(ref["mean"][ref["size"] >= 5].rename("ref").reset_index(), on=["region", "year"])
        x = x.assign(rel=x.year - x.onset, y=x.v - x.ref)
        x = x.merge(x[x.rel.between(-5, -1)].groupby("pid").y.mean().rename("b"), on="pid")
        x["y"] = x.y - x.b
        q = x[x.rel.between(-5, -1)]
        tr = q.rel - q.groupby("pid").rel.transform("mean")
        return [x[x.rel.between(1, 5)].y.mean(), x[x.rel.between(6, 8)].y.mean(), (q.y * tr).sum() / (tr ** 2).sum()]

    rows = []
    for lab, k in [("changed in both products", True), ("other", False)]:
        s = m[(m.group == "stable") | ((m.group == "persist") & m.onset.between(2005, 2016) & (m.both == k))].reset_index(drop=True)
        e, se, n = jack(s, stat)
        rows += [summ(e[j], se[j], n, {"points_group": lab, "points": s[s.group == "persist"].pid.nunique(), "term": t})
                 for j, t in enumerate(["years 1 to 5", "years 6 to 8", "pretrend"])]
    save(rows, "fcstiming")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for s in sys.argv[1:] or ["diffveg", "diffsoil", "stock", "reversing", "fcstiming"]:
        globals()[f"sec_{s}"]()
