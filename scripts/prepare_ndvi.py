"""GIMMS-3G+ NDVI: monthly maximum composites, basin means and 0.1 degree grid."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_products import basin_means
from grid import GRID_DIR, LAT, LON, PROC, ROOT

SRC = ROOT / "data" / "ndvi"


def load():
    ds = xr.open_mfdataset(sorted(SRC.glob("ndvi3g_geo_*_yrb.nc")), combine="by_coords",
                           data_vars="minimal", coords="minimal", compat="override")
    ndvi = ds.ndvi.astype("float32")
    flag = (ds.percentile // 2000).astype("int16")
    ndvi = ndvi.where((ndvi > -5000) & (flag < 2)) / 10000.0
    monthly = ndvi.resample(time="MS").max().load()
    return monthly.where(monthly >= -0.3)


def main():
    nd = load()
    times = pd.to_datetime(nd.time.values)
    vals, _ = basin_means(nd, "lat", "lon")
    basin = pd.concat([pd.DataFrame({"basin": b, "date": times, "ndvi": v}) for b, v in vals.items()])
    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / "ndvi_basin_monthly.csv"
    basin.sort_values(["basin", "date"]).to_csv(out, index=False, float_format="%.4f")
    print(f"wrote {out}: {basin.basin.nunique()} basins, {times.min():%Y-%m} to {times.max():%Y-%m}")

    g = nd.interp(lat=LAT, lon=LON, method="linear").rename("ndvi")
    g.attrs = {"units": "1", "long_name": "monthly maximum NDVI (GIMMS-3G+), bilinear to 0.1 degree"}
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    gout = GRID_DIR / "ndvi_monthly.nc"
    g.to_dataset().to_netcdf(gout, encoding={"ndvi": {"zlib": True, "complevel": 4, "dtype": "float32"}})
    print(f"wrote {gout}: {g.shape}, missing {float(g.isnull().mean()):.3f}")


if __name__ == "__main__":
    main()
