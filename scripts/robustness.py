"""Robustness checks of the binary design on the common 2002-2022 sample."""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_att import OUTCOMES, prepare
from grid import GRID_DIR, LON, PROC, ROOT

RES = ROOT / "results"


def fit(cell, year, ry, D, y, w=None, x=None, keep=None, iters=100):
    """Imputation ATT after region-year demeaning, with optional control weights w and one covariate x."""
    w = np.ones(y.size) if w is None else w
    u = D == 0
    nry = ry.max() + 1
    m = np.bincount(ry[u], w[u] * y[u], nry) / np.maximum(np.bincount(ry[u], w[u], nry), 1e-12)
    ok = np.bincount(ry[u], minlength=nry)[ry] >= 2
    y = y - m[ry]
    if x is not None:
        x = x - (np.bincount(ry[u], w[u] * x[u], nry) / np.maximum(np.bincount(ry[u], w[u], nry), 1e-12))[ry]
    nc, nt = cell.max() + 1, year.max() + 1
    s = u & ok
    cu, tu, yu, wu = cell[s], year[s], y[s], w[s]
    xu = x[s] if x is not None else None
    wc, wt = np.bincount(cu, wu, nc), np.bincount(tu, wu, nt)
    a, b, beta = np.zeros(nc), np.zeros(nt), 0.0
    for _ in range(iters):
        r = yu - (beta * xu if xu is not None else 0)
        a = np.bincount(cu, wu * (r - b[tu]), nc) / np.maximum(wc, 1e-12)
        b = np.bincount(tu, wu * (r - a[cu]), nt) / np.maximum(wt, 1e-12)
        if xu is not None:
            e = yu - a[cu] - b[tu]
            beta = np.sum(wu * xu * e) / np.sum(wu * xu * xu)
    tr = (D == 1) & ok & (np.bincount(cu, minlength=nc)[cell] >= 3) & (np.bincount(tu, minlength=nt)[year] >= 3)
    if keep is not None:
        tr &= keep
    res = y - a[cell] - b[year] - (beta * x if x is not None else 0)
    return tr, res


def att(*args, **kw):
    tr, res = fit(*args, **kw)
    return float(np.mean(res[tr])) if tr.any() else np.nan


def codes(df):
    return (pd.factorize(df.cell)[0], pd.factorize(df.year)[0],
            pd.factorize(df.region.astype(str) + "_" + df.year.astype(str))[0], df.D.values, df.y.values)


def boot(df, stat, reps, rng, block="block"):
    blocks = df[block].unique()
    groups = {b: g for b, g in df.groupby(block)}
    out = []
    for _ in range(reps):
        draw = rng.choice(blocks, blocks.size, replace=True)
        s = pd.concat([groups[b].assign(cell=groups[b].cell.astype(np.int64) * 1000 + k)
                       for k, b in enumerate(draw)], ignore_index=True)
        out.append(stat(s))
    return np.array(out, dtype=float)


def summary(name, var, est, bs, extra=None):
    bs = bs[np.isfinite(bs)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = max(2 * min((bs >= 0).mean(), (bs <= 0).mean()), 1 / max(len(bs), 1))
    row = {"analysis": name, "var": var, "est": est, "ci_lo": lo, "ci_hi": hi, "boot_p": p}
    print(row | (extra or {}), flush=True)
    return row | (extra or {})


def covariates():
    from prepare_drought import elevation
    cells = pd.read_parquet(PROC / "grid_panel.parquet", columns=["cell", "lat", "lon", "crop90"]).drop_duplicates("cell")
    iy, ix = (cells.cell // LON.size).values, (cells.cell % LON.size).values
    dr = xr.open_dataset(GRID_DIR / "drought_monthly.nc").sel(time=slice("1982", "2022"))
    cells["p_mean"] = dr.p.groupby("time.year").sum().mean("year").values[iy, ix]
    e = elevation()
    cells["elev"] = e.sel(lat=xr.DataArray(cells.lat.values), lon=xr.DataArray(cells.lon.values), method="nearest").values
    lc = xr.open_dataset(GRID_DIR / "clcd_annual.nc")
    gain = {k: (lc[k].sel(year=2022) - lc[k].sel(year=1990)).values[iy, ix] for k in ["forest", "shrub", "grass"]}
    g = pd.DataFrame(gain)
    cells["type"] = g.idxmax(axis=1).values
    return cells.set_index("cell")


def odds_weights(df, cov):
    c = cov.loc[df.cell.unique()]
    treated = df.groupby("cell").g.max().reindex(c.index) > 0
    X = c[["elev", "p_mean", "crop90", "lat", "lon"]].values
    X = (X - X.mean(0)) / X.std(0)
    ps = LogisticRegression(max_iter=1000).fit(X, treated).predict_proba(X)[:, 1]
    w = pd.Series(np.where(treated, 1.0, ps / (1 - ps)), index=c.index)
    return df.cell.map(w).values, c.assign(w=w.values, treated=treated.values)


def balance_table(c):
    rows = []
    for k in ["elev", "p_mean", "crop90", "lat", "lon"]:
        t, n = c[c.treated][k], c[~c.treated]
        sd = np.sqrt((t.var() + n[k].var()) / 2)
        rows.append({"covariate": k, "treated": t.mean(), "control": n[k].mean(),
                     "control_weighted": np.average(n[k], weights=n.w), "smd_raw": (t.mean() - n[k].mean()) / sd,
                     "smd_weighted": (t.mean() - np.average(n[k], weights=n.w)) / sd})
    return pd.DataFrame(rows)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 499
    sections = sys.argv[2:] or ["balanced", "placebo", "pseudo", "intensity", "weighted", "types", "blocks2", "dose", "fdr"]
    rng = None
    rows = []
    pairs = [(k, v) for k, vs in OUTCOMES.items() for v in vs]
    cov = covariates() if {"weighted", "types"} & set(sections) else None

    if "balanced" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"balanced")])
        bins = {"0-3": (0, 3), "4-7": (4, 7), "8-11": (8, 11), "12+": (12, 99)}
        for k, v in [("chronic", "smci50"), ("chronic", "smci100"), ("chronic", "cci"), ("acute", "sm"), ("acute", "pml_etr")]:
            df = prepare(k, v)
            df = df[(df.g == 0) | df.g.between(2005, 2010)].reset_index(drop=True)
            rel = (df.year - df.g).where(df.g > 0)
            masks = lambda d: {b: ((d.year - d.g).between(a, z) & (d.g > 0)).values for b, (a, z) in bins.items()}
            est = {b: att(*codes(df), keep=m) for b, m in masks(df).items()}
            bs = boot(df, lambda s: [att(*codes(s), keep=m) for m in masks(s).values()], reps, rng)
            for j, b in enumerate(bins):
                yrs = df.year[(rel >= bins[b][0]) & (rel <= bins[b][1])]
                rows.append(summary("balanced", v, est[b], bs[:, j],
                                    {"component": k, "bin": b, "years": f"{yrs.min()}-{yrs.max()}" if len(yrs) else ""}))
            rows.append(summary("balanced_diff_12+_minus_0-3", v, est["12+"] - est["0-3"], bs[:, 3] - bs[:, 0], {"component": k}))

    if "placebo" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"placebo")])
        for k, v in [("chronic", "p"), ("chronic", "pet"), ("chronic", "spei"), ("acute", "p"), ("acute", "pet"), ("acute", "spei")]:
            df = prepare(k, v)
            rows.append(summary("placebo", v, att(*codes(df)), boot(df, lambda s: att(*codes(s)), reps, rng), {"component": k}))
        df0 = prepare("acute", "sm")
        p = pd.read_parquet(PROC / "grid_panel.parquet", columns=["cell", "year", "intensity", "n_dry"])
        for col in ["intensity", "n_dry"]:
            df = df0.merge(p, on=["cell", "year"]).assign(y=lambda d: d[col])
            rows.append(summary("placebo", col, att(*codes(df)), boot(df, lambda s: att(*codes(s)), reps, rng), {"component": "acute"}))

    if "pseudo" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"pseudo")])
        for k, v in pairs:
            df = prepare(k, v)
            df = df[(df.g == 0) | (df.year < df.g)].copy()
            df["D"] = ((df.g > 0) & (df.year >= df.g - 4)).astype(int)
            rows.append(summary("pseudo_onset_-4", v, att(*codes(df)), boot(df, lambda s: att(*codes(s)), reps, rng), {"component": k}))

    if "intensity" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"intensity")])
        p = pd.read_parquet(PROC / "grid_panel.parquet", columns=["cell", "year", "intensity"])
        for v in OUTCOMES["acute"]:
            df = prepare("acute", v).merge(p, on=["cell", "year"])
            f = lambda s: att(*codes(s), x=s.intensity.values)
            rows.append(summary("intensity_control", v, f(df), boot(df, f, reps, rng), {"component": "acute"}))

    if "weighted" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"weighted")])
        for k, v in pairs:
            df = prepare(k, v)
            w, c = odds_weights(df, cov)
            if (k, v) == pairs[0]:
                bt = balance_table(c)
                bt.to_csv(RES / "balance_weights.csv", index=False, float_format="%.4g")
                print(bt.round(3).to_string(index=False))
            est = att(*codes(df), w=w)
            bs = boot(df.assign(w=w), lambda s: att(*codes(s), w=s.w.values), reps, rng)
            rows.append(summary("weighted_controls", v, est, bs, {"component": k}))

    if "types" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"types")])
        for k, v in pairs:
            df = prepare(k, v)
            t = df.cell.map(cov["type"])
            est = {ty: att(*codes(df), keep=(t == ty).values) for ty in ["forest", "shrub", "grass"]}
            n = {ty: int(df[(df.g > 0) & (t == ty)].cell.nunique()) for ty in est}
            bs = boot(df.assign(orig=df.cell), lambda s: [att(*codes(s), keep=(s.orig.map(cov["type"]) == ty).values)
                                                          for ty in ["forest", "shrub", "grass"]], reps, rng)
            for j, ty in enumerate(["forest", "shrub", "grass"]):
                rows.append(summary("type", v, est[ty], bs[:, j], {"component": k, "bin": ty, "treated_cells": n[ty]}))

    if "blocks2" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"blocks2")])
        for k, v in pairs:
            df = prepare(k, v)
            rows.append(summary("blocks_2deg", v, att(*codes(df)), boot(df, lambda s: att(*codes(s)), reps, rng, "region"),
                                {"component": k}))

    if "dose" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"dose")])
        for k, v in pairs:
            df = prepare(k, v)

            def slope(s):
                tr, res = fit(*codes(s))
                c = s.conv.values[tr]
                return 0.1 * np.polyfit(c, res[tr], 1)[0] if tr.sum() > 10 else np.nan
            rows.append(summary("dose_per_10pp", v, slope(df), boot(df, slope, reps, rng), {"component": k}))

    if "fdr" in sections:
        rng = np.random.default_rng([2026, zlib.crc32(b"fdr")])
        m = pd.read_csv(RES / "bootstrap_att_999.csv")
        p = m.boot_p.values
        order = np.argsort(p)
        q = np.empty_like(p)
        q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        m["bh_q"] = np.minimum(q, 1)
        m.to_csv(RES / "bootstrap_att_999_fdr.csv", index=False, float_format="%.4g")
        print(m[["component", "var", "att", "boot_p", "bh_q"]].round(3).to_string(index=False))

    if rows:
        out = pd.DataFrame(rows)
        tag = "_".join(sections)
        out.to_csv(RES / f"robustness_{tag}.csv", index=False, float_format="%.4g")
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    main()
