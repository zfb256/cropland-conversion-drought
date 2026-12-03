"""Imputation ATT with region-year adjustment and 1 degree block-bootstrap standard errors."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import ROOT
from grid_did import COMMON, estimable, panel

OUTCOMES = {"chronic": ["smci50", "smci100", "cci", "sm"], "acute": ["sm", "smci50", "smci100", "pml_etr"]}


def att(cell, year, ry, D, y, iters=100, keep=None):
    """Imputation ATT after region-year demeaning; keep masks the treated cell-years to average over."""
    u = D == 0
    ry_mean = np.bincount(ry[u], y[u], ry.max() + 1) / np.maximum(np.bincount(ry[u], minlength=ry.max() + 1), 1)
    ry_n = np.bincount(ry[u], minlength=ry.max() + 1)
    ok = ry_n[ry] >= 2
    y = y - ry_mean[ry]
    nc, nt = cell.max() + 1, year.max() + 1
    cu, tu, yu = cell[u & ok], year[u & ok], y[u & ok]
    ncu, ntu = np.bincount(cu, minlength=nc), np.bincount(tu, minlength=nt)
    a, b = np.zeros(nc), np.zeros(nt)
    for _ in range(iters):
        a = np.bincount(cu, yu - b[tu], nc) / np.maximum(ncu, 1)
        b = np.bincount(tu, yu - a[cu], nt) / np.maximum(ntu, 1)
    tr = (D == 1) & ok & (ncu[cell] >= 3) & (ntu[year] >= 3)
    if keep is not None:
        tr &= keep
    return float(np.mean(y[tr] - a[cell[tr]] - b[year[tr]]))


def prepare(kind, v):
    p, _, _ = panel(float(os.environ.get("TREAT_MIN", 0.10)), float(os.environ.get("NEVER_MAX", 0.02)))
    p = p[p.crop90 >= float(os.environ.get("MIN_CROP90", 0.05))]
    p = p.dropna(subset=[f"{x}_bg" for x in COMMON])
    if kind == "acute":
        p = p.dropna(subset=[f"{x}_d" for x in COMMON])
        d = estimable(p[(p.n_dry >= 1) & (p.n_bg >= 2)].dropna(subset=[f"{v}_d"]))
        y = d[f"{v}_d"]
    else:
        d = estimable(p[p.n_bg >= 2].dropna(subset=[f"{v}_bg"]))
        y = d[f"{v}_bg"]
    region = (np.floor((d.lat - 32) / 2) * 100 + np.floor((d.lon - 95) / 2)).astype(int)
    return pd.DataFrame({"cell": d.cell.values, "block": d.block.values, "year": d.year.values,
                         "region": region.values, "D": d.D.values, "y": y.values, "g": d.g.values,
                         "conv": d.conv.values, "lat": d.lat.values, "lon": d.lon.values, "crop90": d.crop90.values})


def codes(df, cell):
    year = pd.factorize(df.year)[0]
    ry = pd.factorize(df.region.astype(str) + "_" + df.year.astype(str))[0]
    return pd.factorize(cell)[0], year, ry, df.D.values, df.y.values


def boot(df, reps, rng):
    blocks = df.block.unique()
    groups = {b: g for b, g in df.groupby("block")}
    est = np.empty(reps)
    for r in range(reps):
        draw = rng.choice(blocks, blocks.size, replace=True)
        parts = [groups[b].assign(cell=groups[b].cell.astype(np.int64) * 1000 + k) for k, b in enumerate(draw)]
        s = pd.concat(parts, ignore_index=True)
        est[r] = att(*codes(s, s.cell.values))
    return est


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 499
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 2026)
    rows = []
    for kind, vs in OUTCOMES.items():
        for v in vs:
            df = prepare(kind, v)
            b0 = att(*codes(df, df.cell.values))
            bs = boot(df, reps, rng)
            se = bs.std(ddof=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            p = 2 * min((bs >= 0).mean(), (bs <= 0).mean())
            rows.append({"component": kind, "var": v, "n": len(df), "att": b0, "se": se, "z_p": None,
                         "ci_lo": lo, "ci_hi": hi, "boot_p": max(p, 1 / reps)})
            from scipy.stats import norm
            rows[-1]["z_p"] = 2 * norm.sf(abs(b0 / se))
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    tag = os.environ.get("RESULT_TAG", "")
    out.to_csv(ROOT / "results" / f"bootstrap_att_{reps}{tag}.csv", index=False, float_format="%.4g")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    main()
