"""PML-V2.2a monthly ET and components, 0.1 degree, 2000-2024; credentials in ~/.tpdc_pml_ftp."""
import ftplib
import sys
import time
from pathlib import Path

import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "pml"
TMP = OUT / "_tmp"
VARS = ["ET", "Ec", "Es", "Ei"]
YEARS = range(2000, 2025)


def connect():
    cfg = {}
    for line in (Path.home() / ".tpdc_pml_ftp").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    ftp = ftplib.FTP()
    ftp.encoding = "utf-8"
    ftp.connect(cfg["host"], int(cfg.get("port", 21)), timeout=300)
    ftp.login(cfg["user"], cfg["password"])
    ftp.set_pasv(True)
    return ftp


def get(remote, local, tries=30):
    for attempt in range(1, tries + 1):
        try:
            ftp = connect()
            ftp.voidcmd("TYPE I")
            size = ftp.size(remote)
            have = local.stat().st_size if local.exists() else 0
            if have < size:
                with open(local, "ab") as fh:
                    ftp.retrbinary(f"RETR {remote}", fh.write, blocksize=1 << 20, rest=have or None)
            ftp.quit()
            if local.stat().st_size == size:
                return local
        except ftplib.all_errors as e:
            print(f"{local.name}: {type(e).__name__}, retry {attempt}", flush=True)
            time.sleep(min(20 * attempt, 300))
    raise RuntimeError(f"failed: {remote}")


def one(var, year):
    dst = OUT / f"pml_{var}_{year}_monthly_yrb.nc"
    if dst.exists():
        return
    name = f"PML-V2.2a-MODIS_{var}_{year}.nc"
    try:
        f = get(f"/PML/V2.2a-MODIS/monthly/{var}/{name}", TMP / name)
    except RuntimeError:
        print(var, year, "missing", flush=True)
        return
    with xr.open_dataset(f) as ds:
        lat = "lat" if "lat" in ds.coords else "latitude"
        lon = "lon" if "lon" in ds.coords else "longitude"
        sl = slice(42, 32) if ds[lat][0] > ds[lat][-1] else slice(32, 42)
        sub = ds.sel({lat: sl, lon: slice(95, 120)}).load()
    sub.to_netcdf(dst)
    f.unlink()
    print(var, year, "ok", dict(sub.sizes), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    for var in sys.argv[1:] or VARS:
        for year in YEARS:
            one(var, year)
