"""Event study of precipitation and SPEI-3 around the onset of conversion."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_att import prepare
from grid import ROOT
from robustness import fit
from estimators import binary_codes, jack, summ, use

RES = ROOT / "results"
LEAD = 5


def sec_precipevent():
    use("grid_panel_fixed.parquet")
    rows = []
    rels = range(-LEAD, 13)
    for kind, v in [("chronic", "p"), ("acute", "p"), ("acute", "spei")]:
        d = prepare(kind, v)
        d = d[d.g > 0].reset_index(drop=True)
        d["D"] = (d.year >= d.g - LEAD).astype(int)  # pre-onset years become out-of-sample

        def stat(s):
            tr, res = fit(*binary_codes(s, "region"))
            rel = (s.year - s.g).values
            return [res[tr & (rel == r)].mean() if (tr & (rel == r)).any() else np.nan for r in rels]
        e, se, n = jack(d, stat)
        for j, r in enumerate(rels):
            rows.append(summ(e[j], se[j], n, {"component": kind, "var": v, "rel": r,
                                              "n": int(((d.year - d.g) == r).sum())}))
        print(kind, v, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "precipitation_event.csv", index=False, float_format="%.5g")
    print(out.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    for s in sys.argv[1:] or ["precipevent"]:
        globals()[f"sec_{s}"]()
