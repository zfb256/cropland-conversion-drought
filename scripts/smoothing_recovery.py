"""Recovery of an injected effect after spatial smoothing of the converted share (1, 3 and 5 cells)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_att import prepare
from estimators import PANELS, codes, continuous_data, slope, use
from grid import LAT, LON, PROC, ROOT
from robustness import fit


def smoothed_c(size):
    p = pd.read_parquet(PROC / PANELS["fixed"], columns=["cell", "year", "conv"]).dropna()
    out = {}
    pad = size // 2
    for y, g in p.groupby("year"):
        a = np.zeros((LAT.size, LON.size))
        a[g.cell // LON.size, g.cell % LON.size] = g.conv.values
        if size > 1:
            ap = np.pad(a, pad, mode="edge")
            cs = ap.cumsum(0).cumsum(1)
            cs = np.pad(cs, ((1, 0), (1, 0)))
            a = (cs[size:, size:] - cs[:-size, size:] - cs[size:, :-size] + cs[:-size, :-size]) / size ** 2
        out[y] = a
    return out


def main():
    use(PANELS["fixed"])
    rows = []
    for k, v in [("acute", "sm"), ("chronic", "sm")]:
        dc = continuous_data(k, v).reset_index(drop=True)
        db = prepare(k, v)
        db = db[db.g > 0].reset_index(drop=True)
        for size in (1, 3, 5):
            sc = smoothed_c(size)
            sc_c = np.array([sc[y][c // LON.size, c % LON.size] for c, y in zip(dc.cell, dc.year)])
            sc_b = np.array([sc[y][c // LON.size, c % LON.size] for c, y in zip(db.cell, db.year)])
            r = {"component": k, "kernel_cells": size}
            for unit, adj in [(None, "year"), (2.0, "region2")]:
                b0 = slope(dc, unit)[0]
                b1 = slope(dc.assign(y=dc.y + sc_c), unit)[0]
                r[f"continuous_{adj}"] = b1 - b0
            tr, res0 = fit(*codes(db))
            tr1, res1 = fit(*codes(db.assign(y=db.y + sc_b)))
            r["binary_preferred"] = (res1[tr1].mean() - res0[tr].mean()) / db.conv.values[tr1].mean()
            rows.append(r)
            print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "smoothing_recovery.csv", index=False, float_format="%.5g")
    print(out.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
