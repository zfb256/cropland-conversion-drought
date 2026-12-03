"""Staggered difference-in-differences on the cell-year panel (two-stage estimator of Gardner 2022)."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import PROC, ROOT

VARS = ["ndvi", "sif", "sm", "sms", "e", "etr", "cci", "ssebop", "lst", "pml", "pml_etr", "smci10", "smci50", "smci100"]

COMMON = ["sm", "sms", "e", "etr", "cci", "pml", "pml_etr", "smci10", "smci50", "smci100"]


def panel(treat_min, never_max):
    p = pd.read_parquet(PROC / os.environ.get("GRID_PANEL", "grid_panel.parquet"))
    p = p.dropna(subset=["conv"])
    mx = p.groupby("cell").conv.max()
    first = p[p.conv >= treat_min].groupby("cell").year.min()
    never = mx.index[mx < never_max]
    p = p[p.cell.isin(first.index) | p.cell.isin(never)].copy()
    p["g"] = p.cell.map(first).fillna(0).astype(int)
    p["D"] = ((p.g > 0) & (p.year >= p.g)).astype(int)
    p["inten"] = p.intensity - p.intensity.mean()
    p["rel"] = np.where(p.g > 0, (p.year - p.g).clip(-8, 12), -1000)
    return p, len(first), len(never)


def estimable(d, min_untreated=3):
    """Keep cells and years with enough untreated observations for the first-stage fixed effects."""
    for _ in range(3):
        u = d[d.D == 0]
        cells = u.groupby("cell").size()
        years = u.groupby("year").size()
        d = d[d.cell.isin(cells.index[cells >= min_untreated]) & d.year.isin(years.index[years >= min_untreated])]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treat-min", type=float, default=0.10)
    ap.add_argument("--never-max", type=float, default=0.02)
    ap.add_argument("--common", action="store_true")
    args = ap.parse_args()
    p, nt, nn = panel(args.treat_min, args.never_max)
    if args.common:
        p = p.dropna(subset=[f"{v}_d" for v in COMMON])
    print(f"treated cells {nt}, never-treated {nn}, cell-years {len(p)}")
    rows, ev = [], []
    for v in [v for v in VARS if f"{v}_d" in p]:
        d = estimable(p[(p.n_dry >= 1) & (p.n_bg >= 2)].dropna(subset=[f"{v}_d", "inten"]))
        if d.empty:
            continue
        m = pf.did2s(d, yname=f"{v}_d", first_stage="~ inten | cell + year", second_stage="~ D + D:inten",
                     treatment="D", cluster="block")
        t = m.tidy()
        rows.append({"var": v, "n": len(d), "cells": d.cell.nunique(), "treated": int(d[d.g > 0].cell.nunique()), "att_b": t.loc["D", "Estimate"], "att_se": t.loc["D", "Std. Error"],
                     "att_p": t.loc["D", "Pr(>|t|)"], "ixd_b": t.loc["D:inten", "Estimate"],
                     "ixd_se": t.loc["D:inten", "Std. Error"], "ixd_p": t.loc["D:inten", "Pr(>|t|)"]})
        bg = estimable(p[p.n_bg >= 2].dropna(subset=[f"{v}_bg"]))
        mb = pf.did2s(bg, yname=f"{v}_bg", first_stage="~ 0 | cell + year", second_stage="~ D",
                      treatment="D", cluster="block").tidy()
        rows[-1] |= {"placebo_b": mb.loc["D", "Estimate"], "placebo_p": mb.loc["D", "Pr(>|t|)"]}
        if v in {"sm", "etr", "cci"}:
            es = pf.did2s(d, yname=f"{v}_d", first_stage="~ inten | cell + year",
                          second_stage="~ i(rel, ref=-1000)", treatment="D", cluster="block").tidy()
            es = es[es.index.str.contains("rel")]
            es["var"] = v
            ev.append(es)
    out = pd.DataFrame(rows)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    tag = f"t{args.treat_min}_n{args.never_max}" + ("_common" if args.common else "")
    out.to_csv(res / f"did2s_{tag}.csv", index=False, float_format="%.4g")
    if ev:
        pd.concat(ev).to_csv(res / f"did2s_event_{tag}.csv", float_format="%.4g")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if ev:
        e = pd.concat(ev)
        e["rel"] = e.index.str.split("::").str[-1].astype(float)
        pre = e[e.rel < -1]
        print("pre-period coefficients (should be ~0):")
        print(pre.groupby("var").apply(lambda g: pd.Series({"mean": g.Estimate.mean(), "share_p<0.05": (g["Pr(>|t|)"] < 0.05).mean()}),
                                       include_groups=False).round(3))


if __name__ == "__main__":
    main()
