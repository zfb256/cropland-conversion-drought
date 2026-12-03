"""MODIS MOD11C3 v061 monthly day and night LST, 2000-2022, stored as int16 (x 0.02 K, 0 = fill)."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import earthaccess
import numpy as np
import rasterio
from pyhdf.SD import SD, SDC
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import fetch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "modis_lst"
TMP = OUT / "_tmp"
RES = 0.05
ROWS = slice(int((90 - 42) / RES), int((90 - 32) / RES))  # CMG grid starts at 90N, 180W
COLS = slice(int((95 + 180) / RES), int((120 + 180) / RES))


def one(granule):
    url = next(u for u in granule.data_links() if u.endswith(".hdf"))
    name = Path(url).name
    ydoy = name.split(".")[1][1:]
    y, doy = int(ydoy[:4]), int(ydoy[4:])
    month = (np.datetime64(f"{y}-01-01") + np.timedelta64(doy - 1, "D")).astype(object).month
    dst = OUT / f"lst_{y}{month:02d}_yrb.tif"
    if dst.exists():
        return
    hdf = fetch(url, TMP / name, netrc=True)
    sd = SD(str(hdf), SDC.READ)
    day = sd.select("LST_Day_CMG")[ROWS, COLS]
    night = sd.select("LST_Night_CMG")[ROWS, COLS]
    sd.end()
    transform = from_origin(95, 42, RES, RES)
    prof = dict(driver="GTiff", height=day.shape[0], width=day.shape[1], count=2, dtype="uint16", crs="EPSG:4326",
                transform=transform, nodata=0, compress="deflate")
    with rasterio.open(dst, "w", **prof) as out:
        out.write(day.astype("uint16"), 1)
        out.write(night.astype("uint16"), 2)
        out.descriptions = ("LST_Day_CMG", "LST_Night_CMG")
    hdf.unlink()
    print(y, month, "ok", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("NETRC", str(Path.home() / ".netrc"))
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    a = sys.argv[1:]
    y0, y1 = (int(a[0]), int(a[1])) if a else (2000, 2022)
    earthaccess.login(strategy="netrc")
    granules = earthaccess.search_data(short_name="MOD11C3", version="061", temporal=(f"{y0}-01-01", f"{y1}-12-31"))
    print(len(granules), "granules", flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, granules))
