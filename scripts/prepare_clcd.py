"""CLCD class fractions and cropland-to-vegetation conversion per basin and 0.1 degree cell."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import GRID_DIR, LAT, LON, PROC, ROOT, cell_index

SRC = ROOT / "data" / "clcd"
BND = ROOT / "data" / "hydromlyr" / "0_basin_boundary"
BASE_YEAR = 1990
YEARS = [1985] + list(range(1990, 2026))
B = 10  # 30 m pixels per 300 m block edge
STRIP = 1000  # rows read at a time (multiple of B)
VARS = ["crop", "forest", "shrub", "grass", "conv"]


def block_sums(year):
    """Per 300 m block: number of valid pixels and pixel counts for each variable."""
    with rasterio.open(SRC / f"CLCD_{year}_yrb.tif") as cur, rasterio.open(SRC / f"CLCD_{BASE_YEAR}_yrb.tif") as base:
        h, w = (cur.height // B) * B, (cur.width // B) * B
        out = {k: np.zeros((h // B, w // B), np.uint8) for k in ["valid"] + VARS}
        for r0 in range(0, h, STRIP):
            n = min(STRIP, h - r0)
            win = ((r0, r0 + n), (0, w))
            a = cur.read(1, window=win)
            b = base.read(1, window=win)
            veg = (a >= 2) & (a <= 4)
            layers = {"valid": a > 0, "crop": a == 1, "forest": a == 2, "shrub": a == 3, "grass": a == 4,
                      "conv": (b == 1) & veg}
            sl = slice(r0 // B, (r0 + n) // B)
            for k, m in layers.items():
                out[k][sl] = m.reshape(n // B, B, w // B, B).sum((1, 3), dtype=np.uint8)
        transform = cur.transform * Affine.scale(B)
        crs = cur.crs
    return year, out, transform, crs


def block_geometry(shape, transform, crs):
    x = transform.c + (np.arange(shape[1]) + 0.5) * transform.a
    y = transform.f + (np.arange(shape[0]) + 0.5) * transform.e
    xx, yy = np.meshgrid(x, y)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
    iy, ix = cell_index(lat, lon)
    flat = np.where(iy >= 0, iy * LON.size + ix, -1)
    basins = {}
    for shp in sorted(BND.glob("*.shp")):
        geom = gpd.read_file(shp).to_crs(crs).union_all()
        m = rasterize([(geom, 1)], out_shape=shape, transform=transform, all_touched=False, dtype="uint8")
        basins[shp.stem] = np.flatnonzero(m)
    return flat, basins


def main():
    years = YEARS if len(sys.argv) == 1 else [int(a) for a in sys.argv[1:]]
    ncell = LAT.size * LON.size
    grid = {k: np.full((len(years), LAT.size, LON.size), np.nan, np.float32) for k in VARS}
    rows, geo = [], None
    with ProcessPoolExecutor(max_workers=3) as pool:
        for year, s, transform, crs in pool.map(block_sums, years):
            if geo is None:
                geo = block_geometry(s["valid"].shape, transform, crs)
            flat, basins = geo
            t = years.index(year)
            v = s["valid"].ravel().astype(np.float64)
            ok = flat >= 0
            vc = np.bincount(flat[ok], v[ok], ncell)
            for k in VARS:
                num = np.bincount(flat[ok], s[k].ravel()[ok], ncell)
                grid[k][t] = np.where(vc > 0, num / np.maximum(vc, 1), np.nan).reshape(LAT.size, LON.size)
            for bid, idx in basins.items():
                den = v[idx].sum()
                rows.append({"basin": bid, "year": year,
                             **{k: s[k].ravel()[idx].sum(dtype=np.int64) / den if den else np.nan for k in VARS}})
            print(year, "ok", flush=True)
    df = pd.DataFrame(rows).sort_values(["basin", "year"])
    df.loc[df.year < BASE_YEAR, "conv"] = np.nan
    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / "clcd_basin_annual.csv"
    df.to_csv(out, index=False, float_format="%.5f")
    print(f"wrote {out}: {df.basin.nunique()} basins, {len(years)} years")

    ds = xr.Dataset({k: (("year", "lat", "lon"), grid[k]) for k in VARS},
                    coords={"year": years, "lat": LAT, "lon": LON})
    ds["conv"] = ds.conv.where(ds.year >= BASE_YEAR)
    for k, name in zip(VARS, ["cropland", "forest", "shrub", "grassland",
                              f"cropland in {BASE_YEAR} converted to forest, shrub or grassland"]):
        ds[k].attrs = {"units": "fraction of valid 30 m pixels", "long_name": name}
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    gout = GRID_DIR / "clcd_annual.nc"
    ds.to_netcdf(gout, encoding={k: {"zlib": True, "complevel": 4} for k in VARS})
    print(f"wrote {gout}")


if __name__ == "__main__":
    main()
