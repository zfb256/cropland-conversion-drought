"""GIMMS-3G+ NDVI, 1981-2022 (doi:10.3334/ORNLDAAC/2187); needs an Earthdata login in ~/.netrc."""
import os
from pathlib import Path

import earthaccess
import xarray as xr

from fetch import fetch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "ndvi"
TMP = OUT / "_tmp"


def main():
    os.environ.setdefault("NETRC", str(Path.home() / ".netrc"))
    earthaccess.login(strategy="netrc")
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    granules = earthaccess.search_data(short_name="Global_Veg_Greenness_GIMMS_3G_2187")
    print(len(granules), "granules", flush=True)
    for g in granules:
        url = next(u for u in g.data_links() if u.endswith((".nc", ".nc4")))
        name = Path(url).name
        dst = OUT / f"{Path(name).stem}_yrb.nc"
        if dst.exists():
            continue
        src = fetch(url, TMP / name, netrc=True)
        with xr.open_dataset(src) as ds:
            lat = "lat" if "lat" in ds.coords else "latitude"
            lon = "lon" if "lon" in ds.coords else "longitude"
            sl = slice(42, 32) if ds[lat][0] > ds[lat][-1] else slice(32, 42)
            ds.sel({lat: sl, lon: slice(95, 120)}).load().to_netcdf(dst)
        src.unlink()
        print(name, "ok", flush=True)


if __name__ == "__main__":
    main()
