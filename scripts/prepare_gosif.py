"""GOSIF v3 monthly SIF: basin means and 0.1 degree grid."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_products import basin_means
from grid import GRID_DIR, LAT, LON, PROC, ROOT

SRC = ROOT / "data" / "gosif"


def load():
    files = sorted(SRC.glob("GOSIF_*_yrb.tif"))
    arrs, times = [], []
    for f in files:
        with rasterio.open(f) as r:
            a = r.read(1).astype("float32")
            if not arrs:
                t = r.transform
                lon = t.c + (np.arange(r.width) + 0.5) * t.a
                lat = t.f + (np.arange(r.height) + 0.5) * t.e
        a[a >= 32766] = np.nan
        arrs.append(a * 1e-4)
        ym = f.stem.split("_")[1]
        times.append(pd.Timestamp(int(ym[:4]), int(ym[4:6]), 1))
    return xr.DataArray(np.stack(arrs), dims=("time", "lat", "lon"),
                        coords={"time": times, "lat": np.round(lat, 3), "lon": np.round(lon, 3)}, name="sif")


def main():
    sif = load()
    vals, _ = basin_means(sif, "lat", "lon")
    times = pd.DatetimeIndex(sif.time.values)
    df = pd.concat([pd.DataFrame({"basin": b, "date": times, "sif": v}) for b, v in vals.items()])
    out = PROC / "gosif_basin_monthly.csv"
    df.sort_values(["basin", "date"]).to_csv(out, index=False, float_format="%.5f")
    print(f"wrote {out}: {df.basin.nunique()} basins, {times.min():%Y-%m} to {times.max():%Y-%m}")

    g = sif.coarsen(lat=2, lon=2).mean()
    g = g.assign_coords(lat=np.round(g.lat.values, 2), lon=np.round(g.lon.values, 2)).reindex(lat=LAT, lon=LON)
    g.attrs = {"units": "W m-2 um-1 sr-1", "long_name": "GOSIF v3 SIF, 2 x 2 mean to 0.1 degree"}
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    gout = GRID_DIR / "gosif_monthly.nc"
    g.to_dataset().to_netcdf(gout, encoding={"sif": {"zlib": True, "complevel": 4, "dtype": "float32"}})
    print(f"wrote {gout}: {g.shape}, missing {float(g.isnull().mean()):.3f}")


if __name__ == "__main__":
    main()
