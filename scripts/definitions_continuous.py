"""Continuous design for each CLCD definition of conversion, 2002-2021, per 10 pp of converted share."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_att import COMMON, OUTCOMES
from grid import GRID_DIR, LON, PROC, ROOT
from robustness import covariates
from estimators import PANELS, continuous_data, jack, slope, summ, use

RES = ROOT / "results"
TREAT = ["orig", "persist", "filtered", "single", "persist_forest"]
UP = "upland cells (>=1000 m)"
VEG = ["ndvi250", "evi250", "lai500", "sif", "ndvi", "lst", "ssebop", "et", "pml_ec", "s_gleam"]


def save(rows, name):
    out = pd.DataFrame(rows)
    out.to_csv(RES / f"definitions_continuous_{name}.csv", index=False, float_format="%.5g")
    return out


def shares():
    ds = xr.open_dataset(GRID_DIR / "clcd_persistent.nc")
    cells = pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique()
    iy, ix = cells // LON.size, cells % LON.size
    return ds, cells, pd.concat([pd.DataFrame({"cell": cells, "year": int(y)} | {k: ds[k].sel(year=y).values[iy, ix] for k in TREAT})
                                 for y in ds.year.values], ignore_index=True)


def sec_reversal():
    ds, cells, s = shares()
    rows = []
    for k in TREAT:
        q = s.pivot(index="cell", columns="year", values=k)
        d = q.diff(axis=1).loc[:, 2002:]
        g = q >= 0.10
        onset = g.idxmax(axis=1)[g.any(axis=1)]
        late = onset[onset >= 2005]
        rows.append({"treatment": k, "mean_1999": q[1999].mean(), "mean_2004": q[2004].mean(), "mean_2021": q[2021].mean(),
                     "share_changes_negative": (d < 0).values.mean(), "gross_up": d.clip(lower=0).values.sum(),
                     "gross_down": -d.clip(upper=0).values.sum(), "cells_ge_10pct": len(onset), "onset_ge_2005": len(late),
                     "onset_ge_2005_falls_below": np.mean([(q.loc[c, y:] < 0.10).any() for c, y in late.items()]) if len(late) else np.nan,
                     "corr_with_orig_changes": np.corrcoef(d.values.ravel(), s.pivot(index="cell", columns="year", values="orig").diff(axis=1).loc[:, 2002:].values.ravel())[0, 1]})
    print(save(rows, "reversal").round(3).T.to_string(), flush=True)
    iy, ix = cells // LON.size, cells % LON.size
    n, b = ds.orig_n.values[:, iy, ix].sum(1), ds.orig_back.values[:, iy, ix].sum(1)
    px = pd.DataFrame({"year": ds.year.values, "converted_pixels": n, "cropland_again_by_2022": b / np.maximum(n, 1)})
    px.to_csv(RES / "definitions_continuous_reversal_pixels.csv", index=False, float_format="%.5g")
    print(px[px.year.isin([1995, 2000, 2005, 2010, 2015, 2020])].to_string(index=False), flush=True)


def slopes(d, unit, tol=1e-7, iters=300):
    """estimators.slope for each treatment definition separately, sharing the demeaning and stopping at convergence."""
    cell = pd.factorize(d.cell)[0]
    r = 0 if unit is None else np.floor((d.lat.values - 32) / unit).astype(int) * 1000 + np.floor((d.lon.values - 95) / unit).astype(int)
    g = pd.factorize(r * 10000 + d.year.values)[0]
    cc, cg = np.bincount(cell), np.bincount(g)
    out = []
    for z in ["y"] + TREAT:
        x = d[z].values.astype(float)
        s = x.std() + 1e-12
        for _ in range(iters):
            x = x - (np.bincount(cell, x) / cc)[cell]
            m = np.bincount(g, x) / cg
            x = x - m[g]
            if np.abs(m).max() < tol * s:
                break
        out.append(x)
    return np.array([(out[0] * x).sum() / (x * x).sum() for x in out[1:]])


def panel_data(p, v, part):
    """Continuous-design rows for outcome v in background ('bg') or drought ('dry') months."""
    q = p[(p.n_bg >= 2) & ((p.n_dry >= 1) | (part == "bg"))].dropna(subset=[f"{v}_{part}"])
    return q[["cell", "block", "year", "lat", "lon"] + TREAT].assign(y=q[f"{v}_{part}"])


def sec_firststage():
    warnings.simplefilter("ignore")
    _, _, s = shares()
    cov = covariates()
    cols = ["cell", "block", "year", "lat", "lon", "conv", "n_bg", "n_dry"] + sorted({f"{x}_bg" for x in COMMON + VEG} | {f"{x}_dry" for x in VEG})
    p = pd.read_parquet(PROC / PANELS["fixed"], columns=cols)
    p = p.dropna(subset=["conv"] + [f"{x}_bg" for x in COMMON])
    p = p[p.year.between(2002, 2021)].merge(s, on=["cell", "year"])
    vcf = xr.open_dataset(GRID_DIR / "modis_vcf_annual.nc")
    sets = [(v, part, panel_data(p, v, part)) for v in VEG for part in ("bg", "dry")]
    base = p[p.n_bg >= 2]
    for v in ("vcf_tree", "vcf_nontree"):
        a = vcf[v].values
        y = a[base.year.values - 2000, base.cell.values // LON.size, base.cell.values % LON.size]
        sets.append((v, "annual", base[["cell", "block", "year", "lat", "lon"] + TREAT].assign(y=y).dropna()))
    rows = []
    for v, part, d0 in sets:
        for sample in ("all cells", UP):
            d = (d0 if sample == "all cells" else d0[d0.cell.map(cov["elev"]) >= 1000]).reset_index(drop=True)
            for unit, adj in [(None, "year"), (2.0, "region2")]:
                e, se, n = jack(d, lambda x: slopes(x, unit))
                for j, k in enumerate(TREAT):
                    rows.append(summ(e[j], se[j], n, {"var": v, "months": part, "sample": sample, "adjust": adj, "treatment": k,
                                                      "n": len(d)}, 0.1))
        save(rows, "firststage")
        print(v, part, "done", flush=True)


def sec_main():
    warnings.simplefilter("ignore")
    use(PANELS["fixed"])
    _, _, s = shares()
    cov = covariates()
    rows = []
    for k, v in [(k, v) for k, vs in OUTCOMES.items() for v in vs] + [("chronic", "sms"), ("acute", "sms"), ("acute", "cci")]:
        d0 = continuous_data(k, v)
        d0 = d0[d0.year <= 2021].merge(s, on=["cell", "year"])
        for sample in ("all cells", UP):
            d = (d0 if sample == "all cells" else d0[d0.cell.map(cov["elev"]) >= 1000]).reset_index(drop=True)
            for unit, adj in [(None, "year"), (2.0, "region2")]:
                e, se, n = jack(d, lambda x: slopes(x, unit))
                for j, t in enumerate(TREAT):
                    rows.append(summ(e[j], se[j], n, {"component": k, "var": v, "sample": sample, "adjust": adj, "treatment": t,
                                                      "n": len(d)}, 0.1))
        print(k, v, "done", flush=True)
    save(rows, "main")


def sec_unreported():
    warnings.simplefilter("ignore")
    use(PANELS["fixed"])
    cov = covariates()
    rows = []
    for v in ["sms", "sm", "cci", "smci10", "lst", "ssebop"]:
        for k in ("chronic", "acute"):
            d0 = continuous_data(k, v)
            for sample in ("all cells", UP):
                d = (d0 if sample == "all cells" else d0[d0.cell.map(cov["elev"]) >= 1000]).reset_index(drop=True)
                for unit, adj in [(None, "year"), (2.0, "region2")]:
                    e, se, n = jack(d, lambda x: slope(x, unit)[0])
                    rows.append(summ(e[0], se[0], n, {"component": k, "var": v, "sample": sample, "adjust": adj, "n": len(d)}, 0.1))
    print(save(rows, "unreported").round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["reversal", "firststage", "main", "unreported"]:
        globals()[f"sec_{s}"]()
