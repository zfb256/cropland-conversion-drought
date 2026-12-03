"""CLCD and YRCC_LPLC as treatments on the same cells, 2002-2018, per 10 pp of converted share."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions_continuous
from bootstrap_att import COMMON, OUTCOMES
from grid import GRID_DIR, LAT, LON, PROC, ROOT
from robustness import covariates
from estimators import PANELS, continuous_data, jack, summ, use
from definitions_continuous import UP, VEG, panel_data, slopes
from definitions_designs import trend_rows

RES = ROOT / "results"
T = ["clcd_orig", "clcd_persist", "yrcc_orig", "yrcc_persist"]
definitions_continuous.TREAT = T
DIFF = {"yrcc_persist - clcd_persist": (3, 1), "clcd: persist - orig": (1, 0), "yrcc: persist - orig": (3, 2)}
PAIRS = [(k, v) for k, vs in OUTCOMES.items() for v in vs]
Y0, Y1 = 2002, 2018


def save(rows, name):
    pd.DataFrame(rows).to_csv(RES / f"product_comparison_{name}.csv", index=False, float_format="%.5g")
    print(name, "written", len(rows), flush=True)


def shares():
    """Cell-years 1990-2022 of both products on the common cells."""
    ds = {p: xr.open_dataset(GRID_DIR / f"conv22_{p}.nc") for p in ("clcd", "yrcc")}
    cells = np.sort(pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique())
    iy, ix = cells // LON.size, cells % LON.size
    ok = (ds["yrcc"].valid_frac.values[iy, ix] >= 0.95 * ds["clcd"].valid_frac.values[iy, ix])
    cells, iy, ix = cells[ok], iy[ok], ix[ok]
    out = [pd.DataFrame({"cell": cells, "year": int(y)} | {f"{p}_{k}": ds[p][k].sel(year=y).values[iy, ix] for p in ds for k in ("orig", "persist", "filtered", "single", "persist_forest", "crop")})
           for y in ds["clcd"].year.values]
    return ds, cells, pd.concat(out, ignore_index=True)


def sec_stability():
    ds, cells, s = shares()
    iy, ix = cells // LON.size, cells % LON.size
    rows = []
    for p in ds:
        n, b = ds[p].orig_n.sel(year=2010).values[iy, ix].sum(), ds[p].orig_back.sel(year=2010).values[iy, ix].sum()
        for k in ("orig", "persist", "filtered", "single", "persist_forest"):
            q = s.pivot(index="cell", columns="year", values=f"{p}_{k}")
            d = q.diff(axis=1).loc[:, Y0:Y1]
            w = q.loc[:, Y0:Y1]
            w = w.sub(w.mean(axis=1), axis=0)
            rows.append({"product": p, "definition": k, "cells": len(q), "mean_1999": q[1999].mean(), "mean_2004": q[2004].mean(), "mean_2018": q[2018].mean(),
                         "share_changes_negative": (d < 0).values.mean(), "gross_up": d.clip(lower=0).values.sum(), "gross_down": -d.clip(upper=0).values.sum(),
                         "cells_ge_10pct": int((q.loc[:, :Y1].max(axis=1) >= 0.1).sum()), "within_sd": (w - w.mean()).values.std(),
                         "pixels_2010_cropland_again_by_2022": b / n if k == "orig" else np.nan,
                         "crop_1990": s[s.year == 1990][f"{p}_crop"].mean(), "crop_2018": s[s.year == 2018][f"{p}_crop"].mean()})
    a = []
    for k in ("orig", "persist"):
        x, y = (s.pivot(index="cell", columns="year", values=f"{p}_{k}") for p in ("clcd", "yrcc"))
        dx, dy = x.diff(axis=1).loc[:, Y0:Y1].values.ravel(), y.diff(axis=1).loc[:, Y0:Y1].values.ravel()
        gx, gy = (x[Y1] - x[Y0 - 1]), (y[Y1] - y[Y0 - 1])
        a.append({"definition": k, "corr_level_2018": np.corrcoef(x[Y1], y[Y1])[0, 1], "corr_yearly_change": np.corrcoef(dx, dy)[0, 1], "corr_change_2001_2018": np.corrcoef(gx, gy)[0, 1]})
    save(rows, "stability")
    save(a, "agreement")
    print(pd.DataFrame(rows).round(3).T.to_string(), "\n", pd.DataFrame(a).round(3).to_string(), flush=True)


def sec_timing():
    _, cells, s = shares()
    s["region"] = np.floor((LAT[s.cell // LON.size] - 32) / 2).astype(int) * 100 + np.floor((LON[s.cell % LON.size] - 95) / 2).astype(int)
    rows = []
    for k in ("orig", "persist"):
        v = [f"clcd_{k}", f"yrcc_{k}"]
        w = [s.pivot(index="cell", columns="year", values=x) for x in v]
        for h, years in ((1, range(2002, 2019)), (3, range(2004, 2019)), (5, range(2006, 2019))):
            a, b = ((x[list(years)].values - x[[y - h for y in years]].values).ravel() for x in w)
            rows.append({"definition": k, "quantity": f"change over {h} years", "cells": len(w[0]), "clcd_minus_yrcc_years": np.nan, "corr": np.corrcoef(a, b)[0, 1]})
        d = s[s.year.between(Y0, Y1)].copy()
        g = [d.region * 10000 + d.year, d.cell]
        for _ in range(500):
            z = d[v].copy()
            for q in g:
                d[v] = d[v] - d.groupby(q.values)[v].transform("mean")
            if (d[v] - z).abs().max().max() < 1e-9:
                break
        else:
            raise RuntimeError("two-way demeaning did not converge")
        rows.append({"definition": k, "quantity": "share net of cell and region-year effects", "cells": d.cell.nunique(), "clcd_minus_yrcc_years": np.nan, "corr": np.corrcoef(d[v[0]], d[v[1]])[0, 1]})
        if k == "persist":
            on, ok = [], True
            for x in w:
                n = x.diff(axis=1).loc[:, 1991:Y1]
                on.append((n * n.columns.values).sum(axis=1) / n.sum(axis=1))
                ok = ok & (x[Y1] > 0.05)
            a, b = on[0][ok], on[1][ok]
            rows.append({"definition": k, "quantity": "mean year of onset, cells above 5% in both", "cells": int(ok.sum()), "clcd_minus_yrcc_years": (a - b).mean(), "corr": np.corrcoef(a, b)[0, 1]})
    save(rows, "timing")
    print(pd.DataFrame(rows).round(3).to_string(), flush=True)


def estimates(d0, cov, extra):
    rows = []
    for sample in ("all cells", UP):
        d = (d0 if sample == "all cells" else d0[d0.cell.map(cov["elev"]) >= 1000]).reset_index(drop=True)
        for unit, adj in [(None, "year"), (2.0, "region2")]:
            def stat(x, u=unit):
                s = slopes(x, u)
                return np.r_[s, [s[i] - s[j] for i, j in DIFF.values()]]
            e, se, n = jack(d, stat)
            rows += [summ(e[j], se[j], n, extra | {"sample": sample, "adjust": adj, "term": t, "n": len(d), "cells": d.cell.nunique()}, 0.1) for j, t in enumerate(T + list(DIFF))]
    print(extra, flush=True)
    return rows


def panel():
    _, cells, s = shares()
    cols = ["cell", "block", "year", "lat", "lon", "conv", "n_bg", "n_dry"] + sorted({f"{x}_bg" for x in COMMON + VEG} | {f"{x}_dry" for x in VEG})
    p = pd.read_parquet(PROC / PANELS["fixed"], columns=cols).dropna(subset=["conv"] + [f"{x}_bg" for x in COMMON])
    return p[p.year.between(Y0, Y1)].merge(s[["cell", "year"] + T], on=["cell", "year"])


def sec_veg():
    cov, p = covariates(), panel()
    rows = []
    for v in VEG:
        rows += estimates(panel_data(p, v, "bg"), cov, {"var": v, "months": "bg"})
    vcf = xr.open_dataset(GRID_DIR / "modis_vcf_annual.nc")
    b = p[p.n_bg >= 2]
    for v in ("vcf_tree", "vcf_nontree"):
        y = vcf[v].values[b.year.values - 2000, b.cell.values // LON.size, b.cell.values % LON.size]
        rows += estimates(b[["cell", "block", "year", "lat", "lon"] + T].assign(y=y).dropna(), cov, {"var": v, "months": "annual"})
    save(rows, "veg")


def soil(k, v, s):
    use(PANELS["fixed"])
    d = continuous_data(k, v)
    return d[d.year.between(Y0, Y1)].merge(s, on=["cell", "year"])


def sec_soil():
    cov = covariates()
    _, _, s = shares()
    rows = []
    for k, v in PAIRS:
        rows += estimates(soil(k, v, s[["cell", "year"] + T]), cov, {"component": k, "var": v})
    save(rows, "soil")


def sec_trends():
    _, _, s = shares()
    rows = []
    for t in T:
        q = s[["cell", "year", t]].rename(columns={t: "c"}).sort_values(["cell", "year"])
        q["lead3"] = q.groupby("cell").c.shift(-3) - q.c
        q = q[q.year <= Y1]
        if t.endswith("persist"):
            q.loc[q.year > Y1 - 3, "lead3"] = np.nan  # persistent shares are complete only up to 2018
        p = panel()
        for v in ("ndvi250", "evi250", "lai500", "sif", "pml_ec"):
            d = panel_data(p, v, "bg")[["cell", "block", "year", "lat", "lon", "y"]].merge(q, on=["cell", "year"])
            rows += trend_rows(d, {"treatment": t, "component": "veg", "var": v})
        print(t, flush=True)
        save(rows, "trends")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for s in sys.argv[1:] or ["stability", "timing", "veg", "soil", "trends"]:
        globals()[f"sec_{s}"]()
