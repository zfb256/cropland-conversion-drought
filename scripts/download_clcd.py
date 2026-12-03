"""CLCD v01 annual land cover, 30 m (Zenodo 18180184), clipped to the catchments."""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

from fetch import fetch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "clcd"
TMP = OUT / "_tmp"
URL = "https://zenodo.org/records/18180184/files/CLCD_v01_{}_albert.tif?download=1"
BND = ROOT / "data" / "hydromlyr" / "0_basin_boundary"


def basin_bounds(crs):
    g = pd.concat([gpd.read_file(p) for p in sorted(BND.glob("*.shp"))])
    return g.to_crs(crs).total_bounds + [-5000, -5000, 5000, 5000]


def main(years):
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    bounds = None
    for y in years:
        dst = OUT / f"CLCD_{y}_yrb.tif"
        if dst.exists():
            continue
        src_path = TMP / f"CLCD_{y}.tif"
        fetch(URL.format(y), src_path)
        with rasterio.open(src_path) as src:
            if bounds is None:
                bounds = basin_bounds(src.crs)
            win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
            data = src.read(1, window=win)
            prof = src.profile | dict(height=data.shape[0], width=data.shape[1],
                                      transform=src.window_transform(win), compress="deflate",
                                      tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        with rasterio.open(dst, "w", **prof) as out:
            out.write(data, 1)
        src_path.unlink()
        print(y, "ok", data.shape, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    years = [y for y in range(1985, 2026) if not 1986 <= y <= 1989]  # 1986-1989 are not in the record
    main([y for y in years if int(a[0]) <= y <= int(a[1])] if a else years)
