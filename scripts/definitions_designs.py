"""Binary designs, trend checks and placebo outcomes for the original and the persistent definition."""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_att import COMMON, OUTCOMES, prepare
from grid import PROC, ROOT
from robustness import covariates, fit
from estimators import add_delta5, bin_att, binary_codes, continuous_data, jack, slope, summ, use
from definitions_continuous import UP, shares

RES = ROOT / "results"
DEFS = ["orig", "persist"]
BASE = {"moving": "grid_panel.parquet", "fixed": "grid_panel_fixed.parquet"}
PAIRS = [(k, v) for k, vs in OUTCOMES.items() for v in vs]
ADJ = [(None, "year"), (2.0, "region2")]


def name(b, t):
    return f"panel_{b}_{t}.parquet"


def save(rows, sec):
    out = pd.DataFrame(rows)
    out.to_csv(RES / f"definitions_designs_{sec}.csv", index=False, float_format="%.5g")
    print(sec, "written", len(out), flush=True)


def sec_panels():
    _, _, s = shares()
    vs = sorted(set(COMMON) | {v for _, v in PAIRS} | {"p", "pet", "spei", "sms"})
    cols = ["cell", "block", "year", "lat", "lon", "crop90", "conv", "n_dry", "n_bg", "intensity"] + [f"{v}_{x}" for v in vs for x in ("bg", "d")]
    for b, f in BASE.items():
        p = pd.read_parquet(PROC / f, columns=cols)
        p = p[p.year <= 2021].merge(s[["cell", "year"] + DEFS], on=["cell", "year"], how="left")
        for t in DEFS:
            q = p.assign(conv=p[t].where(p.year >= 1990, 0.0)).drop(columns=DEFS)
            assert q.conv.notna().all()
            q.to_parquet(PROC / name(b, t), index=False)
    print("panels written", flush=True)


def sec_spec():
    rows = []
    for t, b, (k, v) in itertools.product(DEFS, BASE, PAIRS):
        use(name(b, t))
        full = prepare(k, v)
        for ctrl, adj in itertools.product(["all", "notyet"], ["year", "region"]):
            d = (full if ctrl == "all" else full[full.g > 0]).reset_index(drop=True)
            e, se, n = jack(d, lambda s: bin_att(s, adj))
            rows.append(summ(e[0], se[0], n, {"treatment": t, "component": k, "var": v, "baseline": b, "controls": ctrl, "adjust": adj,
                                              "treated_cells": int(d[d.D == 1].cell.nunique())}))
    save(rows, "spec")


def sec_recovery():
    rows = []
    for t in DEFS:
        use(name("fixed", t))
        for k, v in [("chronic", "smci50"), ("acute", "sm")]:
            full = prepare(k, v)
            for ctrl, adj in itertools.product(["all", "notyet"], ["year", "region"]):
                d = (full if ctrl == "all" else full[full.g > 0]).reset_index(drop=True)
                tr, res = fit(*binary_codes(d.assign(y=d.conv), adj))
                rows.append({"treatment": t, "component": k, "controls": ctrl, "adjust": adj, "recovery": res[tr].mean() / d.conv.values[tr].mean(),
                             "conv_treated": d.conv.values[tr].mean(), "conv_control": d.conv[d.D == 0].mean(),
                             "treated_cells": int(d[tr].cell.nunique())})
    save(rows, "recovery")


def sec_location():
    cov = covariates()
    rows = []
    for t, (k, v) in itertools.product(DEFS, PAIRS):
        use(name("moving", t))
        d = prepare(k, v)
        el = d.cell.map(cov["elev"])
        for lab, x in {"all": d, "notyet": d[d.g > 0], "notyet + valley never (<800 m)": d[(d.g > 0) | (el < 800)],
                       "notyet + upland never (>=1000 m)": d[(d.g > 0) | (el >= 1000)]}.items():
            x = x.reset_index(drop=True)
            e, se, n = jack(x, lambda s: bin_att(s, "year"))
            rows.append(summ(e[0], se[0], n, {"treatment": t, "design": lab, "component": k, "var": v}))
    save(rows, "location")


def samples(d0, cov):
    for s in ("all cells", UP):
        yield s, (d0 if s == "all cells" else d0[d0.cell.map(cov["elev"]) >= 1000]).reset_index(drop=True)


def sec_moving():
    cov = covariates()
    rows = []
    for t, (k, v) in itertools.product(DEFS, PAIRS):
        use(name("moving", t))
        d0 = add_delta5(continuous_data(k, v), name("moving", t))
        for (s, d), (unit, adj) in itertools.product(samples(d0, cov), ADJ):
            e, se, n = jack(d, lambda x: slope(x, unit, ("dc5",))[0])
            rows.append(summ(e[0], se[0], n, {"treatment": t, "component": k, "var": v, "sample": s, "adjust": adj}, 0.1))
        print(t, k, v, flush=True)
    save(rows, "moving")


def trend_rows(d0, extra):
    """Baseline, cell trends, three-year lead and first differences (2 degree region-year effects) for rows with y and c."""
    rows = []
    sets = {"baseline": (d0, ("c",), False), "cell trends": (d0, ("c",), True),
            "lead test": (d0.dropna(subset=["lead3"]), ("c", "lead3"), False)}
    for lab, (d, xc, tr) in sets.items():
        d = d.reset_index(drop=True)
        e, se, n = jack(d, lambda x: slope(x, 2.0, xc, tr))
        rows += [summ(e[j], se[j], n, extra | {"variant": lab, "term": c}, 0.1) for j, c in enumerate(xc)]
    f = d0.sort_values(["cell", "year"]).copy()
    f["dy"], f["dc"] = f.groupby("cell").y.diff(), f.groupby("cell").c.diff()
    f = f[f.groupby("cell").year.diff() == 1].dropna(subset=["dy", "dc"]).reset_index(drop=True)

    def fd(s):
        g = np.floor((s.lat - 32) / 2).astype(int) * 1000 + np.floor((s.lon - 95) / 2).astype(int)
        key = pd.factorize(g.astype(str) + "_" + s.year.astype(str))[0]
        m = np.maximum(np.bincount(key), 1)
        yy = s.dy.values - (np.bincount(key, s.dy.values) / m)[key]
        xx = s.dc.values - (np.bincount(key, s.dc.values) / m)[key]
        return (yy * xx).sum() / (xx * xx).sum()
    e, se, n = jack(f, fd)
    return rows + [summ(e[0], se[0], n, extra | {"variant": "first differences", "term": "c"}, 0.1)]


def leads(t):
    p = pd.read_parquet(PROC / name("fixed", t), columns=["cell", "year", "conv"]).sort_values(["cell", "year"])
    p["lead3"] = p.groupby("cell").conv.shift(-3) - p.conv
    return p


def sec_trends():
    rows = []
    for t, (k, v) in itertools.product(DEFS, PAIRS + [("chronic", "sms")]):
        use(name("fixed", t))
        rows += trend_rows(continuous_data(k, v).merge(leads(t)[["cell", "year", "lead3"]], on=["cell", "year"]),
                           {"treatment": t, "component": k, "var": v})
        print(t, k, v, flush=True)
    save(rows, "trends")


def sec_vegtrends():
    cov = covariates()
    veg = ["ndvi250", "evi250", "lai500", "sif", "pml_ec"]
    p = pd.read_parquet(PROC / BASE["fixed"], columns=["cell", "year"] + [f"{v}_bg" for v in veg])
    rows = []
    for t in DEFS:
        use(name("fixed", t))
        base = continuous_data("chronic", "sm").drop(columns="y").merge(leads(t)[["cell", "year", "lead3"]], on=["cell", "year"])
        for v in veg:
            d0 = base.merge(p[["cell", "year", f"{v}_bg"]].rename(columns={f"{v}_bg": "y"}).dropna(), on=["cell", "year"])
            for s, d in samples(d0, cov):
                rows += trend_rows(d, {"treatment": t, "var": v, "sample": s})
            print(t, v, flush=True)
    save(rows, "vegtrends")


def sec_placebo():
    cov = covariates()
    rows = []
    for t, k, v in itertools.product(DEFS, ("chronic", "acute"), ("p", "pet", "spei")):
        use(name("fixed", t))
        for (s, d), (unit, adj) in itertools.product(samples(continuous_data(k, v), cov), ADJ):
            e, se, n = jack(d, lambda x: slope(x, unit)[0])
            rows.append(summ(e[0], se[0], n, {"treatment": t, "component": k, "var": v, "sample": s, "adjust": adj}, 0.1))
    save(rows, "placebo")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for s in sys.argv[1:] or ["panels", "recovery", "spec", "location", "placebo", "moving", "trends", "vegtrends"]:
        globals()[f"sec_{s}"]()
