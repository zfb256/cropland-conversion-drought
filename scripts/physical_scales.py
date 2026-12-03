"""Standard deviation and mean of each soil-moisture record behind one standardised unit (Section 3.4)."""
import warnings

import numpy as np
import pandas as pd

from bootstrap_att import prepare
from grid import LON, ROOT
from grid_panel import GROW, SD_FIXED, YEARS, esacci, gleam, pml, smci


def scales():
    d = prepare("chronic", "smci50")
    cells = np.unique(d.cell[d.g > 0].values)
    times = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[1]}-12-01", freq="MS")
    months, years = times.month.values, times.year.values
    iy, ix = cells // LON.size, cells % LON.size
    et, ec = pml("ET", times), pml("Ec", times)
    data = {"smci50": smci(50, times), "smci100": smci(100, times), "cci": esacci(times), "sm": gleam("SMrz", times),
            "pml_etr": np.where(et > 1, ec / np.where(et > 1, et, 1), np.nan)}
    ref = (years >= SD_FIXED[0]) & (years <= SD_FIXED[1])
    rows = []
    for v, a in data.items():
        a = a[:, iy, ix]
        rows.append({"var": v, "sd": np.nanmean([np.nanstd(a[(months == m) & ref], axis=0, ddof=1) for m in GROW]),
                     "mean_level": np.nanmean([np.nanmean(a[(months == m) & ref], axis=0) for m in GROW])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    s = scales()
    s.to_csv(ROOT / "results" / "physical_scales.csv", index=False, float_format="%.4g")
    print(s.to_string(index=False))
