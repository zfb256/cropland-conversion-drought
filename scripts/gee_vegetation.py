"""MODIS NDVI, EVI, LAI and VCF means on the 0.1 degree grid from Google Earth Engine."""
import io
import os
import sys
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import GRID_DIR, LAT, LON

PROJECT = os.environ.get("EE_PROJECT")
GRID = {"dimensions": {"width": LON.size, "height": LAT.size},
        "affineTransform": {"scaleX": 0.1, "shearX": 0, "translateX": 95.0, "shearY": 0, "scaleY": -0.1, "translateY": 42.0},
        "crsCode": "EPSG:4326"}
YEARS = range(2000, 2023)
MONTHS = range(4, 11)


def to_grid(img):
    """Mean of all valid native pixels within each 0.1 degree cell."""
    return img.reduceResolution(ee.Reducer.mean(), maxPixels=4096).reproject(crs="EPSG:4326", crsTransform=[0.1, 0, 95, 0, -0.1, 42])


def study_tiles(size=50):
    """Tiles of size x size cells (5 degrees) that contain at least one study cell."""
    p = pd.read_parquet(Path(GRID_DIR).parent / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique()
    rows, cols = p // LON.size, p % LON.size
    return sorted({(r // size * size, c // size * size) for r, c in zip(rows, cols)})


TILES = None


def fetch(img, bands, size=50):
    """Fetch the analysis grid tile by tile (interactive requests are limited in size); cells outside the tiles stay NaN."""
    global TILES
    TILES = TILES or study_tiles(size)
    out = {b: np.full((LAT.size, LON.size), np.nan, "float32") for b in bands}
    for r0, c0 in TILES:
        h, w = min(size, LAT.size - r0), min(size, LON.size - c0)
        grid = {"dimensions": {"width": w, "height": h},
                "affineTransform": {"scaleX": 0.1, "shearX": 0, "translateX": 95.0 + 0.1 * c0, "shearY": 0,
                                    "scaleY": -0.1, "translateY": 42.0 - 0.1 * r0},
                "crsCode": "EPSG:4326"}
        for attempt in range(1, 6):
            try:
                raw = ee.data.computePixels({"expression": img.select(bands), "fileFormat": "NPY", "grid": grid})
                break
            except ee.EEException as e:
                if attempt == 5 or "projection" in str(e) or "not found" in str(e) or "too large" in str(e):
                    raise
                print("retry", attempt, str(e)[:120], flush=True)
                time.sleep(20 * attempt)
        arr = np.load(io.BytesIO(raw))
        for b in bands:
            x = arr[b].astype("float32")
            out[b][r0:r0 + h, c0:c0 + w] = np.where(np.isfinite(x), x, np.nan)
    return out


def vi(y, m):
    s, e = ee.Date.fromYMD(y, m, 1), ee.Date.fromYMD(y, m, 1).advance(1, "month")

    def mask(i):
        q = i.select("SummaryQA")
        return i.select(["NDVI", "EVI"]).updateMask(q.lte(1)).multiply(0.0001)
    c = ee.ImageCollection("MODIS/061/MOD13Q1")
    proj = c.first().select("NDVI").projection()
    return to_grid(c.filterDate(s, e).map(mask).mean().rename(["ndvi250", "evi250"]).setDefaultProjection(proj))


def lai(y, m):
    s, e = ee.Date.fromYMD(y, m, 1), ee.Date.fromYMD(y, m, 1).advance(1, "month")

    def mask(i):
        qc = i.select("FparLai_QC")
        good = qc.bitwiseAnd(1).eq(0).And(qc.rightShift(3).bitwiseAnd(3).eq(0)).And(qc.rightShift(5).bitwiseAnd(7).lte(1))
        return i.select("Lai_500m").updateMask(good.And(i.select("Lai_500m").lte(100))).multiply(0.1)
    c = ee.ImageCollection("MODIS/061/MOD15A2H")
    proj = c.first().select("Lai_500m").projection()
    return to_grid(c.filterDate(s, e).map(mask).mean().rename("lai500").setDefaultProjection(proj))


def sec_monthly():
    out = GRID_DIR / "modis_veg_monthly.nc"
    times = [pd.Timestamp(y, m, 1) for y in YEARS for m in MONTHS]
    data = {v: np.full((len(times), LAT.size, LON.size), np.nan, "float32") for v in ["ndvi250", "evi250", "lai500"]}
    for k, t in enumerate(times):
        a = fetch(vi(t.year, t.month).addBands(lai(t.year, t.month)), ["ndvi250", "evi250", "lai500"])
        for v in data:
            data[v][k] = a[v]
        print(t.strftime("%Y-%m"), {v: round(float(np.nanmean(a[v])), 3) for v in a}, flush=True)
    ds = xr.Dataset({v: (("time", "lat", "lon"), x) for v, x in data.items()},
                    coords={"time": times, "lat": LAT, "lon": LON})
    ds.attrs["source"] = "MODIS MOD13Q1 v061 and MOD15A2H v061 via Google Earth Engine; cell means of valid native pixels"
    ds.to_netcdf(out)
    print("wrote", out, flush=True)


def sec_vcf():
    out = GRID_DIR / "modis_vcf_annual.nc"
    col = ee.ImageCollection("MODIS/061/MOD44B")
    tree, nontree = [], []
    for y in YEARS:
        img = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").first()
        img = img.select(["Percent_Tree_Cover", "Percent_NonTree_Vegetation"]).updateMask(img.select("Percent_Tree_Cover").lte(100))
        a = fetch(to_grid(img.rename(["tree", "nontree"]).toFloat()), ["tree", "nontree"])
        tree.append(a["tree"])
        nontree.append(a["nontree"])
        print(y, round(float(np.nanmean(a["tree"])), 2), round(float(np.nanmean(a["nontree"])), 2), flush=True)
    ds = xr.Dataset({"vcf_tree": (("year", "lat", "lon"), np.array(tree)), "vcf_nontree": (("year", "lat", "lon"), np.array(nontree))},
                    coords={"year": list(YEARS), "lat": LAT, "lon": LON})
    ds.attrs["source"] = "MODIS MOD44B v061 via Google Earth Engine; cell means of valid 250 m pixels"
    ds.to_netcdf(out)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    ee.Initialize(project=PROJECT)
    for s in sys.argv[1:] or ["vcf", "monthly"]:
        globals()[f"sec_{s}"]()
