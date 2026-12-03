"""GLEAM v4.3a monthly variables, 1980-2025 (default E and Et; others by name, e.g. SMs)."""
import os
import sys
import time
from pathlib import Path

import xarray as xr

from gleam_sftp import connect

ROOT = Path(__file__).resolve().parent.parent / "data" / "gleam"
REMOTE = "./data/v4.3a/monthly/{v}/{v}_{y}_GLEAM_v4.3a_MO.nc"
VARS = ["E", "Et"]


def fetch(job):
    v, year = job
    out = ROOT / v
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{v}_{year}_yrb.nc"
    if dst.exists():
        return
    for attempt in range(1, 6):
        try:
            sftp, transport = connect()
            with sftp.open(REMOTE.format(v=v, y=year), "rb") as f:
                ds = xr.open_dataset(f, engine="h5netcdf")
                lat = ds.lat
                sub = ds.sel(lat=slice(42, 32) if lat[0] > lat[-1] else slice(32, 42), lon=slice(95, 120)).load()
            transport.close()
            sub.to_netcdf(dst)
            print(v, year, "ok", flush=True)
            return
        except Exception as e:
            print(v, year, "attempt", attempt, e, file=sys.stderr, flush=True)
            time.sleep(20)
    print(v, year, "FAILED", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or VARS
    jobs = [(v, y) for v in names for y in range(int(os.environ.get("YEAR0", 1980)), int(os.environ.get("YEAR1", 2025)) + 1)]
    for job in jobs:
        fetch(job)
