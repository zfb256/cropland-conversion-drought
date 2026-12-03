"""CLCD conversion at random points against WorldCover, GLC_FCS30D and MODIS NDVI."""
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
from clcd_persistent import YEARS, classify
from grid import LAT, LON, PROC, ROOT

RES = ROOT / "results"
SRC = ROOT / "data" / "clcd"
PROJECT = os.environ.get("EE_PROJECT")
N, KEEP = 60_000, 3000
FCS = [2000, 2005, 2010, 2015, 2021]


def sec_sample():
    rng = np.random.default_rng([2026, zlib.crc32(b"landcover_check")])
    cells = np.sort(pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique())
    pick = rng.choice(cells, N)
    lat = LAT[pick // LON.size] + rng.uniform(-0.05, 0.05, N)
    lon = LON[pick % LON.size] + rng.uniform(-0.05, 0.05, N)
    a = np.zeros((len(YEARS), N), np.uint8)
    for k, y in enumerate(YEARS):
        with rasterio.open(SRC / f"CLCD_{y}_yrb.tif") as r:
            if k == 0:
                px, py = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(lon, lat)
                row, col = np.floor((r.transform.f - py) / 30).astype(int), np.floor((px - r.transform.c) / 30).astype(int)
                o = np.lexsort((col // 512, row // 512))
            a[k, o] = [v[0] for v in r.sample(zip(px[o], py[o]))]
    _, p, _, _, forest = classify(a)
    veg = (a >= 2) & (a <= 4)
    late = veg[(YEARS >= 2005) & (YEARS <= 2021)].any(0)
    persist = p < len(YEARS)
    group = np.select([persist, (a[0] == 1) & late, (a == 1).all(0)], ["persist", "reversing", "stable"], "")
    d = pd.DataFrame({"cell": pick, "lat": lat, "lon": lon, "group": group, "forest": forest & persist,
                      "onset": np.where(persist, YEARS[np.minimum(p, len(YEARS) - 1)], 0), "clcd2021": a[YEARS == 2021][0]})
    print(d.group.value_counts().to_string(), flush=True)
    d = d[d.group != ""].groupby("group").head(KEEP).reset_index(drop=True)
    d.to_csv(RES / "landcover_points.csv", index=False, float_format="%.6f")


def sec_fetch():
    import ee
    ee.Initialize(project=PROJECT)
    pts = pd.read_csv(RES / "landcover_points.csv")
    img = ee.ImageCollection("ESA/WorldCover/v200").mosaic().select("Map").rename("wc2021")
    fcs = ee.ImageCollection("projects/sat-io/open-datasets/GLC-FCS30D/annual").mosaic()  # b1 = 2000 ... b23 = 2022
    for y in FCS:
        img = img.addBands(fcs.select(f"b{y - 1999}").rename(f"fcs{y}"))
    out = []
    for k in range(0, len(pts), 500):
        sub = pts.iloc[k:k + 500]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"i": int(i)}) for i, r in sub.iterrows()])
        for attempt in range(1, 6):
            try:
                f = img.reduceRegions(fc, ee.Reducer.first(), scale=10).getInfo()
                break
            except ee.EEException as e:
                if attempt == 5 or "not found" in str(e):
                    raise
                print("retry", attempt, str(e)[:120], flush=True)
                time.sleep(20 * attempt)
        out.append(pd.DataFrame([x["properties"] for x in f["features"]]).set_index("i"))
        print(k + len(sub), flush=True)
    pts.join(pd.concat(out)).to_csv(RES / "landcover_points_lc.csv", index=False, float_format="%.6f")


def sec_compare():
    d = pd.read_csv(RES / "landcover_points_lc.csv")
    wc = {"crop": d.wc2021 == 40, "tree": d.wc2021 == 10, "shrub": d.wc2021 == 20, "grass": d.wc2021 == 30, "bare_sparse": d.wc2021 == 60}
    cols = {f"wc2021_{k}": v for k, v in wc.items()} | {"wc2021_veg": wc["tree"] | wc["shrub"] | wc["grass"]}
    for y in FCS:
        c = d[f"fcs{y}"]
        cols[f"fcs{y}_crop"] = c.between(10, 20)
        cols[f"fcs{y}_veg"] = c.between(51, 130)
    cols["fcs_crop2000_to_veg2021"] = cols["fcs2000_crop"] & cols["fcs2021_veg"]
    m = pd.DataFrame(cols).astype(float)
    g = d.group.where(~d.forest, "persist, forest").replace("persist", "persist, grass/shrub")
    out = pd.concat([m.groupby(d.group).mean(), m.groupby(g).mean().filter(like="persist,", axis=0)])
    out.insert(0, "n", pd.concat([d.group.value_counts(), g.value_counts().filter(like="persist,")]))
    late = pd.cut(d.onset, [0, 2000, 2004, 2012, 2021], labels=["persist, onset <=2000", "persist, onset 2001-2004", "persist, onset 2005-2012", "persist, onset 2013-2021"])
    byon = m.groupby(late, observed=True).mean()
    byon.insert(0, "n", late.value_counts())
    out = pd.concat([out, byon])
    out.to_csv(RES / "landcover_check.csv", float_format="%.4g")
    print(out.T.round(3).to_string(), flush=True)


def sec_ndvi():
    import ee
    ee.Initialize(project=PROJECT)
    pts = pd.read_csv(RES / "landcover_points.csv")
    col = (ee.ImageCollection("MODIS/061/MOD13Q1").filter(ee.Filter.calendarRange(6, 9, "month"))
           .map(lambda i: i.select("NDVI").updateMask(i.select("SummaryQA").lte(1)).multiply(0.0001).copyProperties(i, ["system:time_start"])))
    img = ee.Image.cat([col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").mean().rename(f"n{y}") for y in range(2000, 2022)])
    out = []
    for k in range(0, len(pts), 250):
        sub = pts.iloc[k:k + 250]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"i": int(i)}) for i, r in sub.iterrows()])
        for attempt in range(1, 9):
            try:
                f = img.reduceRegions(fc, ee.Reducer.first(), scale=250, crs="SR-ORG:6974").getInfo()
                break
            except ee.EEException as e:
                if attempt == 8 or "not found" in str(e) or "crs" in str(e).lower():
                    raise
                print("retry", attempt, str(e)[:120], flush=True)
                time.sleep(30 * attempt)
        out.append(pd.DataFrame([x["properties"] for x in f["features"]]).set_index("i"))
        print(k + len(sub), flush=True)
    pts.join(pd.concat(out)).to_csv(RES / "landcover_points_ndvi.csv", index=False, float_format="%.5f")


def sec_timing():
    from estimators import jack, summ
    d = pd.read_csv(RES / "landcover_points_ndvi.csv")
    d["region"] = np.floor((d.lat - 32) / 2).astype(int) * 100 + np.floor((d.lon - 95) / 2).astype(int)
    d["block"] = np.floor(d.lat).astype(int) * 1000 + np.floor(d.lon).astype(int)
    d["pid"] = np.arange(len(d))
    m = d.melt(["pid", "block", "region", "group", "onset"], [f"n{y}" for y in range(2000, 2022)], "year", "v").dropna(subset=["v"])
    m["year"] = m.year.str[1:].astype(int)
    m = m[(m.group == "stable") | ((m.group == "persist") & m.onset.between(2005, 2016))].reset_index(drop=True)
    rels = list(range(-8, 9))

    def stat(s):
        ref = s[s.group == "stable"].groupby(["region", "year"]).v.agg(["mean", "size"])
        ref = ref["mean"][ref["size"] >= 5].rename("ref").reset_index()
        x = s[s.group == "persist"].merge(ref, on=["region", "year"])
        x = x.assign(rel=x.year - x.onset, y=x.v - x.ref)
        pre = x[x.rel.between(-5, -1)]
        x = x.merge(pre.groupby("pid").y.mean().rename("b"), on="pid")
        x["y"] = x.y - x.b
        by = x.groupby("rel").y.mean().reindex(rels).values
        q = x[x.rel.between(-5, -1)]
        tr = q.rel - q.groupby("pid").rel.transform("mean")
        return np.r_[by, x[x.rel.between(1, 5)].y.mean(), (q.y * tr).sum() / (tr ** 2).sum()]
    e, se, n = jack(m, stat)
    pts = m[m.group == "persist"].pid.nunique()
    out = pd.DataFrame([summ(e[j], se[j], n, {"term": str(t), "points": pts}) for j, t in enumerate(rels + ["after", "pretrend"])])
    out.to_csv(RES / "landcover_timing.csv", index=False, float_format="%.5g")
    print(out.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["sample", "fetch", "compare", "ndvi", "timing"]:
        globals()[f"sec_{s}"]()
