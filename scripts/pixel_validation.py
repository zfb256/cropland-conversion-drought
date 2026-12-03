"""NDVI change at 30 m points converted in CLCD against points that remained cropland."""
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LAT, LON, PROC, ROOT
from estimators import jack, summ

SRC = ROOT / "data" / "clcd"
RES = ROOT / "results"
PROJECT = os.environ.get("EE_PROJECT")
YEARS = [1990, 2004, 2010, 2018, 2019, 2020, 2021, 2022]
N_CAND = 600_000
N_KEEP = 15_000
CROP, VEG = 1, (2, 3, 4)  # CLCD classes: 1 cropland, 2 forest, 3 shrub, 4 grassland


def sec_sample():
    rng = np.random.default_rng([2026, zlib.crc32(b"pixel_sample")])
    cells = pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique()
    pick = rng.choice(cells, N_CAND)
    lat = LAT[pick // LON.size] + rng.uniform(-0.05, 0.05, N_CAND)
    lon = LON[pick % LON.size] + rng.uniform(-0.05, 0.05, N_CAND)
    with rasterio.open(SRC / "CLCD_2010_yrb.tif") as r:
        x, y = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(lon, lat)
    cls = {}
    for yr in YEARS:
        with rasterio.open(SRC / f"CLCD_{yr}_yrb.tif") as r:
            cls[yr] = np.fromiter((v[0] for v in r.sample(zip(x, y))), np.uint8, N_CAND)
        print(yr, "read", flush=True)
    late = [cls[y] for y in YEARS if y >= 2018]
    early_crop = (cls[1990] == CROP) & (cls[2004] == CROP)
    conv = early_crop & np.all([np.isin(c, VEG) for c in late], axis=0)
    stable = early_crop & (cls[2010] == CROP) & np.all([c == CROP for c in late], axis=0)
    d = pd.DataFrame({"cell": pick, "lat": lat, "lon": lon, "conv": conv, "stable": stable})
    d = pd.concat([d[d.conv].head(N_KEEP), d[d.stable].head(N_KEEP)], ignore_index=True)
    d["group"] = np.where(d.conv, "converted", "stable_cropland")
    d[["cell", "lat", "lon", "group"]].to_csv(RES / "pixel_points.csv", index=False, float_format="%.6f")
    print(d.group.value_counts().to_string(), f"\n(converted {conv.sum()}, stable {stable.sum()} of {N_CAND} candidates)", flush=True)


def landsat_ndvi(start, end, sensors):
    import ee

    def prep(i):
        qa = i.select("QA_PIXEL")
        clear = qa.bitwiseAnd(0b11111).eq(0).And(qa.rightShift(4).bitwiseAnd(1).eq(0))  # fill, dilated cloud, cirrus, cloud, shadow
        return i.updateMask(clear)

    cols = []
    for name, red, nir in sensors:
        c = (ee.ImageCollection(name).filterDate(start, end).filter(ee.Filter.calendarRange(6, 9, "month"))
             .map(prep).map(lambda i, red=red, nir=nir: i.select([red, nir]).multiply(0.0000275).add(-0.2)
                            .normalizedDifference([nir, red]).rename("ndvi")))
        cols.append(c)
    c = cols[0]
    for o in cols[1:]:
        c = c.merge(o)
    return c.median()


def modis_ndvi(start, end):
    import ee
    c = (ee.ImageCollection("MODIS/061/MOD13Q1").filterDate(start, end).filter(ee.Filter.calendarRange(6, 9, "month"))
         .map(lambda i: i.select("NDVI").updateMask(i.select("SummaryQA").lte(1)).multiply(0.0001)))
    return c.mean().rename("ndvi")


def sec_ndvi():
    import ee
    ee.Initialize(project=PROJECT)
    pts = pd.read_csv(RES / "pixel_points.csv")
    l57 = [("LANDSAT/LT05/C02/T1_L2", "SR_B3", "SR_B4"), ("LANDSAT/LE07/C02/T1_L2", "SR_B3", "SR_B4")]
    l89 = [("LANDSAT/LC08/C02/T1_L2", "SR_B4", "SR_B5")]
    img = (landsat_ndvi("2000-01-01", "2005-01-01", l57).rename("ls_pre")
           .addBands(landsat_ndvi("2018-01-01", "2023-01-01", l89).rename("ls_post"))
           .addBands(modis_ndvi("2000-01-01", "2005-01-01").rename("mod_pre"))
           .addBands(modis_ndvi("2018-01-01", "2023-01-01").rename("mod_post")))
    out = []
    for k in range(0, len(pts), 250):
        sub = pts.iloc[k:k + 250]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"i": int(i)}) for i, r in sub.iterrows()])
        for attempt in range(1, 9):
            try:
                ls = img.select(["ls_pre", "ls_post"]).reduceRegions(fc, ee.Reducer.first(), scale=30).getInfo()
                md = img.select(["mod_pre", "mod_post"]).reduceRegions(fc, ee.Reducer.first(), scale=250).getInfo()
                break
            except ee.EEException as e:
                if attempt == 8:
                    raise
                print("retry", attempt, str(e)[:120], flush=True)
                time.sleep(30 * attempt)
        a = pd.DataFrame([f["properties"] for f in ls["features"]]).set_index("i")
        b = pd.DataFrame([f["properties"] for f in md["features"]]).set_index("i")
        out.append(a.join(b))
        print(k + len(sub), "points", flush=True)
    res = pts.join(pd.concat(out), how="left")
    res.to_csv(RES / "pixel_ndvi.csv", index=False, float_format="%.5f")
    print(res.describe().round(3).to_string(), flush=True)


def sec_compare():
    d = pd.read_csv(RES / "pixel_ndvi.csv")
    d["block"] = (np.floor(d.lat).astype(int) * 1000 + np.floor(d.lon).astype(int))
    d["region"] = (np.floor((d.lat - 32) / 2).astype(int) * 1000 + np.floor((d.lon - 95) / 2).astype(int))
    d["T"] = (d.group == "converted").astype(float)
    rows = []
    for src in ["ls", "mod"]:
        for outcome in ["change", "pre"]:
            y = d[f"{src}_pre"] if outcome == "pre" else d[f"{src}_post"] - d[f"{src}_pre"]
            s = d.assign(dy=y).dropna(subset=["dy"]).reset_index(drop=True)
            for fe in ["none", "region", "cell"]:
                def stat(x, fe=fe):
                    if fe == "none":
                        return x.dy[x["T"] == 1].mean() - x.dy[x["T"] == 0].mean()
                    g = pd.factorize(x[fe])[0]
                    n = np.maximum(np.bincount(g), 1)
                    yy = x.dy.values - (np.bincount(g, x.dy.values) / n)[g]
                    tt = x["T"].values - (np.bincount(g, x["T"].values) / n)[g]
                    return (yy * tt).sum() / (tt * tt).sum()
                e, se, nb = jack(s, stat)
                rows.append(summ(e[0], se[0], nb, {"ndvi": {"ls": "Landsat 30 m", "mod": "MODIS 250 m"}[src],
                                                   "outcome": outcome, "within": fe,
                                                   "n_converted": int((s["T"] == 1).sum()), "n_stable": int((s["T"] == 0).sum()),
                                                   "mean_converted": s.dy[s["T"] == 1].mean(),
                                                   "mean_stable": s.dy[s["T"] == 0].mean()}))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "pixel_validation.csv", index=False, float_format="%.5g")
    print(out.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["sample", "ndvi", "compare"]:
        globals()[f"sec_{s}"]()
