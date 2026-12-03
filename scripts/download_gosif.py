"""GOSIF v3 monthly SIF, 0.05 degree, 2000-2025, stored as int16 (x 0.0001)."""
import gzip
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rasterio
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import fetch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "gosif"
TMP = OUT / "_tmp"
URL = "https://data.globalecology.unh.edu/data/GOSIF_v3/Monthly/GOSIF_{y}.M{m:02d}.tif.gz"
BOX = (95, 32, 120, 42)


def one(ym):
    y, m = ym
    dst = OUT / f"GOSIF_{y}{m:02d}_yrb.tif"
    if dst.exists():
        return
    gz = fetch(URL.format(y=y, m=m), TMP / f"GOSIF_{y}{m:02d}.tif.gz")
    tif = gz.with_suffix("")
    with gzip.open(gz, "rb") as f, open(tif, "wb") as g:
        shutil.copyfileobj(f, g)
    with rasterio.open(tif) as src:
        win = from_bounds(*BOX, transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=win)
        prof = src.profile | dict(height=data.shape[0], width=data.shape[1], transform=src.window_transform(win),
                                  compress="deflate")
    with rasterio.open(dst, "w", **prof) as out:
        out.write(data, 1)
    gz.unlink()
    tif.unlink()
    print(y, m, "ok", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    jobs = [(y, m) for y in range(2000, 2026) for m in range(1, 13) if (y, m) >= (2000, 3)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, jobs))
