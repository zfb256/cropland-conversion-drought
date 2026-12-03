"""USGS SSEBop monthly actual ET (folder etav5), 1 km, 2003-01 to 2022-04, mm per month."""
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rasterio
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import fetch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "ssebop"
TMP = OUT / "_tmp"
URL = "https://edcintl.cr.usgs.gov/downloads/sciweb1/shared/fews/web/global/monthly/etav5/downloads/m{y}{m:02d}.zip"
BOX = (95, 32, 120, 42)


def one(ym):
    y, m = ym
    dst = OUT / f"ssebop_{y}{m:02d}_yrb.tif"
    if dst.exists():
        return
    try:
        z = fetch(URL.format(y=y, m=m), TMP / f"m{y}{m:02d}.zip", tries=10)
    except RuntimeError:
        print(y, m, "missing", flush=True)
        return
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".tif"))
        tif = TMP / f"m{y}{m:02d}.tif"
        tif.write_bytes(zf.read(name))
    with rasterio.open(tif) as src:
        win = from_bounds(*BOX, transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=win)
        prof = src.profile | dict(height=data.shape[0], width=data.shape[1], transform=src.window_transform(win),
                                  compress="deflate", tiled=False)
        prof.pop("blockxsize", None)
        prof.pop("blockysize", None)
    with rasterio.open(dst, "w", **prof) as out:
        out.write(data, 1)
    z.unlink()
    tif.unlink()
    print(y, m, "ok", data.shape, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    a = sys.argv[1:]
    years = range(int(a[0]), int(a[1]) + 1) if a else range(2003, 2023)
    jobs = [(y, m) for y in years for m in range(1, 13) if (y, m) <= (2022, 4)]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, jobs))
