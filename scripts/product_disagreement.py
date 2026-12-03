"""Share of an effect recovered when one product is true and the other is used, and related checks."""
import sys
import warnings
import zlib

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer

import product_comparison as pc
from grid import GRID_DIR, LAT, LON, PROC
from robustness import covariates
from estimators import demean, jack, summ
from definitions_continuous import panel_data
from definitions_designs import trend_rows
from yrcc_persistent import FILES, YEARS, cp

RES = pc.RES


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(RES / f"product_disagreement_{name}.csv", index=False, float_format="%.5g")
    print(d.round(3).to_string(), flush=True)


def sec_recovery():
    p = pc.panel()
    pairs = [("yrcc_persist", "clcd_persist"), ("clcd_persist", "yrcc_persist"), ("yrcc_persist", "clcd_orig"), ("clcd_persist", "clcd_orig")]
    rows = []
    for part in ("bg", "dry"):
        d = panel_data(p, "ndvi250", part).reset_index(drop=True)
        for adj, unit, tr in (("year", None, False), ("region2", 2.0, False), ("region2 + cell trends", 2.0, True)):
            def stat(s):
                z = dict(zip(pc.T, demean(s, unit, [s[t].values for t in pc.T], tr)))
                return [(z[a] * z[b]).sum() / (z[b] ** 2).sum() for a, b in pairs] + [np.corrcoef(z["yrcc_persist"], z["clcd_persist"])[0, 1]]
            e, se, n = jack(d, stat)
            rows += [summ(e[j], se[j], n, {"months": part, "adjust": adj, "truth": a, "used": b, "quantity": "recovery", "n": len(d)}) for j, (a, b) in enumerate(pairs)]
            rows.append(summ(e[-1], se[-1], n, {"months": part, "adjust": adj, "truth": "yrcc_persist", "used": "clcd_persist", "quantity": "correlation", "n": len(d)}))
        f = d.sort_values(["cell", "year"])
        g = f.groupby("cell")
        ok = (g.year.diff() == 1).values
        f = f.assign(**{t: g[t].diff() for t in pc.T})[ok].reset_index(drop=True)

        def fd(s):
            key = [np.floor((s.lat.values - 32) / 2), np.floor((s.lon.values - 95) / 2), s.year.values]
            z = s[pc.T] - s.groupby(key)[pc.T].transform("mean")
            return [(z[a] * z[b]).sum() / (z[b] ** 2).sum() for a, b in pairs]
        e, se, n = jack(f, fd)
        rows += [summ(e[j], se[j], n, {"months": part, "adjust": "first differences", "truth": a, "used": b, "quantity": "recovery", "n": len(f)}) for j, (a, b) in enumerate(pairs)]
    save(rows, "recovery")


def sec_pixels():
    n = 60_000
    rng = np.random.default_rng([2026, zlib.crc32(b"landcover_check")])
    cells = np.sort(pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique())
    pick = rng.choice(cells, n)
    lat = LAT[pick // LON.size] + rng.uniform(-0.05, 0.05, n)
    lon = LON[pick % LON.size] + rng.uniform(-0.05, 0.05, n)
    a = {p: np.zeros((len(YEARS), n), np.uint8) for p in FILES}
    for p in FILES:
        for k, y in enumerate(YEARS):
            with rasterio.open(str(FILES[p]).format(y)) as r:
                if k == 0:
                    px, py = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(lon, lat)
                    o = np.lexsort((px // 15360, py // 15360)) if p == "clcd" else np.lexsort((px // 0.14, py // 0.14))
                v = np.array([x[0] for x in r.sample(zip(px[o], py[o]))])
                a[p][k, o] = np.where((v >= 0) & (v < 255), v, 0)
        print(p, "sampled", flush=True)
    common = np.isin(pick, pc.shares()[1])
    ok = common & (a["clcd"] > 0).all(0) & (a["yrcc"] > 0).all(0)
    on = {p: cp.classify(a[p][:, ok])[1] for p in FILES}
    c, y = (on[p] < len(YEARS) for p in ("clcd", "yrcc"))
    c90, y90 = a["clcd"][0, ok], a["yrcc"][0, ok]
    m = len(c)
    po, pe = (c == y).mean(), c.mean() * y.mean() + (1 - c.mean()) * (1 - y.mean())
    both = c & y
    d = on["clcd"][both] - on["yrcc"][both]
    veg = lambda x: (x >= 2) & (x <= 4)
    rows = [("points valid in both products", m), ("converted in CLCD", c.sum()), ("converted in YRCC_LPLC", y.sum()), ("converted in both", both.sum()),
            ("share of CLCD conversion also converted in YRCC_LPLC", both.sum() / c.sum()), ("share of YRCC_LPLC conversion also converted in CLCD", both.sum() / y.sum()),
            ("kappa", (po - pe) / (1 - pe)), ("both: same onset within 2 years", (np.abs(d) <= 2).mean()), ("both: same onset within 5 years", (np.abs(d) <= 5).mean()),
            ("both: median CLCD minus YRCC_LPLC onset", np.median(d)), ("both: correlation of onset", np.corrcoef(on["clcd"][both], on["yrcc"][both])[0, 1]),
            ("YRCC_LPLC conversion: vegetation in CLCD 1990", veg(c90[y]).mean()), ("YRCC_LPLC conversion: cropland in CLCD 1990", (c90[y] == 1).mean()),
            ("YRCC_LPLC conversion: grassland in CLCD 1990", (c90[y] == 4).mean()), ("CLCD conversion: cropland in YRCC_LPLC 1990", (y90[c] == 1).mean()),
            ("both cropland in 1990", ((c90 == 1) & (y90 == 1)).sum())]
    save([{"quantity": k, "value": v} for k, v in rows], "pixels")


def sec_vcf():
    _, _, s = pc.shares()
    vcf = xr.open_dataset(GRID_DIR / "modis_vcf_annual.nc")
    p = pc.panel()
    b = p[p.n_bg >= 2]
    rows = []
    for t in ("clcd_orig", "clcd_persist", "yrcc_persist"):
        q = s[["cell", "year", t]].rename(columns={t: "c"}).sort_values(["cell", "year"])
        q["lead3"] = q.groupby("cell").c.shift(-3) - q.c
        q = q[q.year <= pc.Y1]
        if t.endswith("persist"):
            q.loc[q.year > pc.Y1 - 3, "lead3"] = np.nan
        for v in ("vcf_tree", "vcf_nontree"):
            y = vcf[v].values[b.year.values - 2000, b.cell.values // LON.size, b.cell.values % LON.size]
            d = b[["cell", "block", "year", "lat", "lon"]].assign(y=y).dropna().merge(q, on=["cell", "year"])
            rows += trend_rows(d, {"treatment": t, "component": "veg", "var": v})
        print(t, flush=True)
    save(rows, "vcf")


def sec_variants():
    _, _, s = pc.shares()
    rows = []
    for k in ("persist", "filtered", "single"):
        x, y = (s.pivot(index="cell", columns="year", values=f"{p}_{k}") for p in ("clcd", "yrcc"))
        dx, dy = (z.diff(axis=1).loc[:, 2002:2018].values.ravel() for z in (x, y))
        on = [(z.diff(axis=1).loc[:, 1991:2018] * np.arange(1991, 2019)).sum(axis=1) / z.diff(axis=1).loc[:, 1991:2018].sum(axis=1) for z in (x, y)]
        ok = (x[2018] > 0.05) & (y[2018] > 0.05)
        rows.append({"definition": k, "corr_yearly_change": np.corrcoef(dx, dy)[0, 1], "corr_mean_onset": np.corrcoef(on[0][ok], on[1][ok])[0, 1], "cells_onset": int(ok.sum())})
    save(rows, "variants")


def sec_placebo():
    cov = covariates()
    s = pc.shares()[2][["cell", "year"] + pc.T]
    rows = []
    for k in ("chronic", "acute"):
        for v in ("p", "pet", "spei"):
            rows += pc.estimates(pc.soil(k, v, s), cov, {"component": k, "var": v})
    save(rows, "placebo")
    d = pc.soil("chronic", "cci", s)
    for v in ("p", "spei"):
        d = d.merge(pc.soil("chronic", v, s)[["cell", "year", "y"]].rename(columns={"y": v}), on=["cell", "year"])
    d = d.reset_index(drop=True)
    rows, ts = [], ["clcd_persist", "yrcc_persist"]
    for name, x in (("none", []), ("precipitation", ["p"]), ("precipitation and SPEI-3", ["p", "spei"])):
        def stat(q):
            z = demean(q, 2.0, [q[c].values for c in ["y"] + x + ts], False)
            b = [np.linalg.lstsq(np.column_stack([z[1 + len(x) + i]] + list(z[1:1 + len(x)])), z[0], rcond=None)[0][0] for i in (0, 1)]
            return np.array(b + [b[1] - b[0]])
        e, se, n = jack(d, stat)
        rows += [summ(e[j], se[j], n, {"covariates": name, "term": t, "n": len(d)}, 0.1) for j, t in enumerate(ts + ["yrcc_persist - clcd_persist"])]
    save(rows, "cci_adjusted")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for s in sys.argv[1:] or ["recovery", "pixels", "vcf", "variants", "placebo"]:
        globals()[f"sec_{s}"]()
