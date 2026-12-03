"""GLEAM v4.3a monthly root-zone soil moisture (SMrz, 1980-2025) for the Yellow River box (32-42N, 95-120E)."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import xarray as xr

from gleam_sftp import connect

OUT = Path(__file__).resolve().parent.parent / "data" / "gleam" / "SMrz"
REMOTE = "./data/v4.3a/monthly/SMrz/SMrz_{}_GLEAM_v4.3a_MO.nc"


def fetch(year):
    dst = OUT / f"SMrz_{year}_yrb.nc"
    if dst.exists():
        return
    for attempt in range(1, 6):
        try:
            sftp, transport = connect()
            with sftp.open(REMOTE.format(year), "rb") as f:
                ds = xr.open_dataset(f, engine="h5netcdf")
                lat = ds.lat
                sub = ds.sel(lat=slice(42, 32) if lat[0] > lat[-1] else slice(32, 42), lon=slice(95, 120)).load()
            transport.close()
            sub.to_netcdf(dst)
            print(year, "ok", flush=True)
            return
        except Exception as e:
            print(year, "attempt", attempt, e, file=sys.stderr, flush=True)
            time.sleep(20)
    print(year, "FAILED", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        pool.map(fetch, range(1980, 2026), chunksize=1)
