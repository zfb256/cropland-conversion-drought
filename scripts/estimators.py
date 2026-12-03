"""Shared functions: samples, two-way fixed-effects slope, binary imputation design, 1 degree block jackknife."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_att import COMMON
from grid import PROC
from robustness import fit

PANELS = {"moving": "grid_panel.parquet", "fixed": "grid_panel_fixed.parquet"}
os.environ["GRID_PANEL"] = PANELS["fixed"]  # default panel; use() selects another


def continuous_data(kind, v):
    p = pd.read_parquet(PROC / os.environ["GRID_PANEL"])
    p = p.dropna(subset=["conv"] + [f"{x}_bg" for x in COMMON])
    p = p[p.year >= 2002]
    if kind == "acute":
        p = p.dropna(subset=[f"{x}_d" for x in COMMON])
        p = p[(p.n_dry >= 1) & (p.n_bg >= 2)].dropna(subset=[f"{v}_d"])
        y = p[f"{v}_d"]
    else:
        p = p[p.n_bg >= 2].dropna(subset=[f"{v}_bg"])
        y = p[f"{v}_bg"]
    region = (np.floor((p.lat - 32) / 2) * 100 + np.floor((p.lon - 95) / 2)).astype(int)
    return pd.DataFrame({"cell": p.cell.values, "block": p.block.values, "year": p.year.values, "lat": p.lat.values,
                         "lon": p.lon.values, "region": region.values, "c": p.conv.values, "y": y.values})


def use(panel):
    os.environ["GRID_PANEL"] = panel


def jack(d, stat):
    """Leave-one-block-out jackknife: estimate, standard error, number of blocks."""
    est = np.atleast_1d(np.asarray(stat(d), float))
    blocks = d.block.unique()
    th = np.array([np.atleast_1d(np.asarray(stat(d[d.block != b].reset_index(drop=True)), float)) for b in blocks])
    n = len(blocks)
    se = np.sqrt((n - 1) / n * np.nansum((th - np.nanmean(th, axis=0)) ** 2, axis=0))
    return est, se, n


def summ(e, se, n, extra, scale=1.0):
    q = tdist.ppf(0.975, n - 1)
    z = e / se if se > 0 else np.nan
    return extra | {"est": e * scale, "se": se * scale, "ci_lo": (e - q * se) * scale, "ci_hi": (e + q * se) * scale,
                    "p": 2 * tdist.sf(abs(z), n - 1), "blocks": n}


def demean(d, unit, Z, trends=False, iters=300):
    """Residualise the columns of Z on cell effects, (region-)year effects and optionally cell linear trends."""
    cell = pd.factorize(d.cell)[0]
    if unit is None:
        g = pd.factorize(d.year)[0]
    else:
        r = np.floor((d.lat - 32) / unit).astype(int) * 1000 + np.floor((d.lon - 95) / unit).astype(int)
        g = pd.factorize(r.astype(str) + "_" + d.year.astype(str))[0]
    nc, ng = cell.max() + 1, g.max() + 1
    cc, cg = np.maximum(np.bincount(cell, minlength=nc), 1), np.maximum(np.bincount(g, minlength=ng), 1)
    tt = d.year.values.astype(float)
    if trends:
        tc = tt - (np.bincount(cell, tt, nc) / cc)[cell]
        tss = np.maximum(np.bincount(cell, tc * tc, nc), 1e-9)
    out = []
    for z in Z:
        r_ = np.asarray(z, float).copy()
        tol = 1e-9 * (r_.std() + 1e-12)
        for _ in range(iters):
            old = r_.copy()
            r_ -= (np.bincount(cell, r_, nc) / cc)[cell]
            r_ -= (np.bincount(g, r_, ng) / cg)[g]
            if trends:
                r_ -= (np.bincount(cell, r_ * tc, nc) / tss)[cell] * tc
            if np.abs(r_ - old).max() < tol:
                break
        out.append(r_)
    return out


def slope(d, unit, xcols=("c",), trends=False):
    res = demean(d, unit, [d.y.values] + [d[c].values for c in xcols], trends)
    y, X = res[0], np.column_stack(res[1:])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def add_delta5(d, panel):
    p = pd.read_parquet(PROC / panel, columns=["cell", "year", "conv"]).sort_values(["cell", "year"])
    p["conv"] = p.conv.fillna(0.0)
    p["prev5"] = p.groupby("cell").conv.transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    p["dc5"] = p.conv - p.prev5
    return d.merge(p[["cell", "year", "dc5"]], on=["cell", "year"]).dropna(subset=["dc5"]).reset_index(drop=True)


def codes(d, unit=2.0):
    if unit is None:
        ry = pd.factorize(d.year)[0]
    else:
        r = np.floor((d.lat - 32) / unit).astype(int) * 1000 + np.floor((d.lon - 95) / unit).astype(int)
        ry = pd.factorize(r.astype(str) + "_" + d.year.astype(str))[0]
    return pd.factorize(d.cell)[0], pd.factorize(d.year)[0], ry, d.D.values, d.y.values


def binary_codes(d, adjust):
    cell = pd.factorize(d.cell)[0]
    year = pd.factorize(d.year)[0]
    ry = pd.factorize(d.region.astype(str) + "_" + d.year.astype(str))[0] if adjust == "region" else year
    return cell, year, ry, d.D.values, d.y.values


def bin_att(d, adjust, keep=None):
    tr, res = fit(*binary_codes(d, adjust), keep=keep)
    return float(res[tr].mean()) if tr.any() else np.nan
