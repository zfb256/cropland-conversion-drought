"""ESA CCI Soil Moisture v09.2 COMBINED, daily to monthly means, 32-42N, 95-120E."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import fetch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "esacci_sm"
TMP = OUT / "_tmp"
URL = ("https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/COMBINED/v09.2/{y}/"
       "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{d}000000-fv09.2.nc")
MIN_DAYS = 10


def day(date):
    f = TMP / f"sm_{date:%Y%m%d}.nc"
    try:
        fetch(URL.format(y=date.year, d=f"{date:%Y%m%d}"), f, tries=10)
    except RuntimeError:
        return None
    with xr.open_dataset(f) as ds:
        lat = ds.lat
        sub = ds.sm.sel(lat=slice(42, 32) if lat[0] > lat[-1] else slice(32, 42), lon=slice(95, 120)).load()
    f.unlink()
    return sub.isel(time=0, drop=True).expand_dims(time=[date])


def year(y):
    dst = OUT / f"esacci_sm_{y}_monthly.nc"
    if dst.exists():
        return
    days = pd.date_range(f"{y}-01-01", f"{y}-12-31")
    with ThreadPoolExecutor(6) as pool:
        parts = [p for p in pool.map(day, days) if p is not None]
    da = xr.concat(parts, dim="time")
    n = da.notnull().resample(time="MS").sum()
    m = da.resample(time="MS").mean().where(n >= MIN_DAYS)
    m.attrs = {"units": "m3 m-3", "long_name": f"monthly mean surface soil moisture (>= {MIN_DAYS} valid days)",
               "source": "ESA CCI SM v09.2 COMBINED", "missing_days": int(len(days) - len(parts))}
    m.rename("sm").to_dataset().to_netcdf(dst, encoding={"sm": {"zlib": True, "dtype": "float32"}})
    print(y, "ok", len(parts), "days", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    a = sys.argv[1:]
    for y in range(int(a[0]), int(a[1]) + 1) if a else range(1982, 2023):
        year(y)
