"""Conversion shares from CLCD and YRCC_LPLC with one rule and records cut at 2022."""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GDAL_CACHEMAX", "256")
import numpy as np
import rasterio
import xarray as xr
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clcd_persistent as cp
from grid import GRID_DIR, LAT, LON, PROC, ROOT, cell_index

YEARS = np.arange(1990, 2023)
cp.YEARS = YEARS  # classify() and add_onsets() use the module's record length
SHARES = cp.SHARES
NCELL = cp.NCELL
FILES = {"clcd": ROOT / "data" / "clcd" / "CLCD_{}_yrb.tif", "yrcc": ROOT / "data" / "yrcc_lplc" / "YRCC_{}.tif"}
H, W = 512, 4096


def cell_lookup(product, src):
    """Function (r0, nr, c0, nc) -> cell of every pixel in the window (-1 outside the study cells)."""
    if product == "clcd":
        b2c = cp.block_cells(src)
        h, w = b2c.shape[0] * cp.B, b2c.shape[1] * cp.B
        return h, w, lambda r0, nr, c0, nc: b2c[(r0 + np.arange(nr)) // cp.B][:, (c0 + np.arange(nc)) // cp.B]
    import pandas as pd
    study = np.zeros(NCELL, bool)
    study[pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique()] = True
    t = src.transform
    assert src.crs.to_epsg() == 4326 and t.b == 0 and t.d == 0
    iy = np.floor((42.0 - (t.f + (np.arange(src.height) + 0.5) * t.e)) / 0.1).astype(int)
    ix = np.floor((t.c + (np.arange(src.width) + 0.5) * t.a - 95.0) / 0.1).astype(int)

    def look(r0, nr, c0, nc):
        y, x = iy[r0:r0 + nr, None], ix[None, c0:c0 + nc]
        ok = (y >= 0) & (y < LAT.size) & (x >= 0) & (x < LON.size)
        f = np.where(ok, y * LON.size + x, 0)
        return np.where(ok & study[f], f, -1)
    return src.height, src.width, look


def run(product):
    srcs = [rasterio.open(str(FILES[product]).format(y)) for y in YEARS]
    assert all(s.shape == srcs[0].shape and s.transform.almost_equals(srcs[0].transform) for s in srcs)
    h, w, look = cell_lookup(product, srcs[0])
    ny = len(YEARS)
    hist = {k: np.zeros((ny, NCELL), np.int64) for k in SHARES}
    orig, back, crop, total = (np.zeros((ny, NCELL), np.int64) for _ in range(4))
    valid, base_n, area = (np.zeros(NCELL, np.int64) for _ in range(3))
    t0 = time.time()
    for r0 in range(0, h, H):
        nr = min(H, h - r0)
        for c0 in range(0, w, W):
            nc = min(W, w - c0)
            cell = look(r0, nr, c0, nc)
            m = cell >= 0
            if not m.any():
                continue
            cm = cell[m]
            area += np.bincount(cm, minlength=NCELL)
            a = np.stack([s.read(1, window=Window(c0, r0, nc, nr))[m] for s in srcs])
            for k in range(ny):
                total[k] += np.bincount(cm[a[k] > 0], minlength=NCELL)
                crop[k] += np.bincount(cm[a[k] == 1], minlength=NCELL)
            valid += np.bincount(cm[a[0] > 0], minlength=NCELL)
            cand = (a[:3] == 1).any(0)
            a, cm = a[:, cand], cm[cand]
            for i in range(0, cm.size, 400_000):
                x, cc = a[:, i:i + 400_000], cm[i:i + 400_000]
                base, p, f, sg, forest = cp.classify(x)
                base_n += np.bincount(cc[base], minlength=NCELL)
                for k, o in (("persist", p), ("filtered", f), ("single", sg)):
                    cp.add_onsets(hist[k], cc, o)
                cp.add_onsets(hist["persist_forest"], cc[forest], p[forest])
                c90 = x[0] == 1
                xx, c3 = x[:, c90], cc[c90]
                later = np.zeros(c3.size, bool)
                for k in range(ny - 1, -1, -1):
                    conv = (xx[k] >= 2) & (xx[k] <= 4)
                    orig[k] += np.bincount(c3[conv], minlength=NCELL)
                    back[k] += np.bincount(c3[conv & later], minlength=NCELL)
                    later |= xx[k] == 1
        print(f"{product} row {r0 + nr}/{h}  {time.time() - t0:.0f} s", flush=True)
    shape = (LAT.size, LON.size)
    den = np.where(valid > 0, valid, np.nan)
    ds = xr.Dataset(coords={"year": YEARS, "lat": LAT, "lon": LON})
    d3 = ("year", "lat", "lon")
    for k in SHARES:
        ds[k] = (d3, (np.cumsum(hist[k], 0) / den).reshape(ny, *shape).astype("float32"))
    with np.errstate(invalid="ignore", divide="ignore"):
        tt = np.where(total > 0, total, np.nan)
        ds["orig"] = (d3, (orig / tt).reshape(ny, *shape).astype("float32"))
        ds["crop"] = (d3, (crop / tt).reshape(ny, *shape).astype("float32"))
        ds["valid_frac"] = (("lat", "lon"), (valid / np.where(area > 0, area, np.nan)).reshape(shape).astype("float32"))
    ds["orig_n"], ds["orig_back"] = (d3, orig.reshape(ny, *shape)), (d3, back.reshape(ny, *shape))
    ds["valid_n"], ds["base_crop"] = (("lat", "lon"), valid.reshape(shape)), (("lat", "lon"), (base_n / den).reshape(shape).astype("float32"))
    ds.attrs["definition"] = "see yrcc_persistent.py; persistent shares are complete only up to onset 2018"
    out = GRID_DIR / f"conv22_{product}.nc"
    ds.to_netcdf(out, encoding={k: {"zlib": True} for k in ds.data_vars})
    print("wrote", out, flush=True)


def selftest():
    n = len(YEARS)

    def px(s):
        return np.array(s + [s[-1]] * (n - len(s)), np.uint8)
    a = np.stack([px([1] * n), px([1] * 10 + [4]), px([1] * 28 + [4]), px([1] * 29 + [4])], 1)
    assert list(cp.classify(a)[1]) == [n, 10, 28, n]
    la, lo = cell_index(np.array([36.02]), np.array([107.17]))
    assert la[0] == np.floor((42.0 - 36.02) / 0.1) and lo[0] == np.floor((107.17 - 95.0) / 0.1)
    print("self-test passed", flush=True)


if __name__ == "__main__":
    selftest()
    for p in sys.argv[1:] or ["clcd", "yrcc"]:
        run(p)
