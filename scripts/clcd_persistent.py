"""CLCD conversion shares 1990-2021 under the original, persistent, filtered and single-switch definitions."""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GDAL_CACHEMAX", "64")
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import GRID_DIR, LAT, LON, PROC, ROOT, cell_index

SRC = ROOT / "data" / "clcd"
YEARS = np.arange(1990, 2026)
OUT_YEARS = np.arange(1990, 2022)
MIN_RUN = 5
B = 10
H, W = 512, 4096  # window, aligned with the 512 x 512 file blocks
NCELL = LAT.size * LON.size
SHARES = ["persist", "persist_forest", "filtered", "single"]


def block_cells(src):
    """0.1 degree cell of each 300 m block (-1 outside the study cells)."""
    nby, nbx = src.height // B, src.width // B
    study = np.zeros(NCELL, bool)
    study[pd.read_parquet(PROC / "grid_panel_fixed.parquet", columns=["cell"]).cell.unique()] = True
    tr = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    x = src.transform.c + (np.arange(nbx) + 0.5) * B * src.transform.a
    out = np.full((nby, nbx), -1, np.int32)
    for r in range(nby):
        y = src.transform.f + (r + 0.5) * B * src.transform.e
        lon, lat = tr.transform(x, np.full(nbx, y))
        iy, ix = cell_index(lat, lon)
        f = np.where(iy >= 0, iy * LON.size + ix, -1)
        out[r] = np.where((f >= 0) & study[np.maximum(f, 0)], f, -1)
    return out


def final_run_onset(v):
    """Index of the first year of the run of True that reaches the last year; n years if the last year is False."""
    n = v.shape[0]
    rev = ~v[::-1]
    length = np.where(rev.any(0), rev.argmax(0), n)
    return n - length


def majority(v, half=2):
    cs = np.concatenate([np.zeros((1, v.shape[1]), np.int16), np.cumsum(v, axis=0, dtype=np.int16)])
    out = np.empty_like(v)
    n = v.shape[0]
    for t in range(n):
        a, b = max(0, t - half), min(n, t + half + 1)
        out[t] = 2 * (cs[b] - cs[a]) > (b - a)
    return out


def classify(a):
    """Onset indices (len(YEARS) = never) for pixels a (years, pixels) and the forest flag."""
    n = len(YEARS)
    crop, veg = a == 1, (a >= 2) & (a <= 4)
    base = crop[:3].sum(0) >= 2
    last = n - MIN_RUN  # latest onset index with MIN_RUN years of record
    p = final_run_onset(veg)
    p = np.where(base & (p <= last) & (p > 0), p, n)
    f = final_run_onset(majority(veg))
    f = np.where(base & (f <= last) & (f > 0), f, n)
    first_non = np.where((~crop).any(0), (~crop).argmax(0), n)
    s = np.where((p < n) & (first_non == p), p, n)
    run = np.arange(n)[:, None] >= p[None]
    forest = 2 * ((a == 2) & run).sum(0) > run.sum(0)
    return base, p, f, s, forest


def add_onsets(hist, cell, onset):
    ok = onset < len(YEARS)
    np.add.at(hist, (onset[ok], cell[ok]), 1)


def main():
    srcs = [rasterio.open(SRC / f"CLCD_{y}_yrb.tif") for y in YEARS]
    b2c = block_cells(srcs[0])
    print("block lookup done", flush=True)
    ny = len(YEARS)
    hist = {k: np.zeros((ny, NCELL), np.int64) for k in SHARES}
    valid, base_n = np.zeros(NCELL, np.int64), np.zeros(NCELL, np.int64)
    orig, back = np.zeros((ny, NCELL), np.int64), np.zeros((ny, NCELL), np.int64)
    valid_y = np.zeros((ny, NCELL), np.int64)
    h, w = b2c.shape[0] * B, b2c.shape[1] * B
    i22 = int(np.flatnonzero(YEARS == 2022)[0])
    t0 = time.time()
    for r0 in range(0, h, H):
        nr = min(H, h - r0)
        for c0 in range(0, w, W):
            nc = min(W, w - c0)
            cell = b2c[(r0 + np.arange(nr)) // B][:, (c0 + np.arange(nc)) // B]
            m = cell >= 0
            if not m.any():
                continue
            cm = cell[m]
            win = Window(c0, r0, nc, nr)
            a = np.empty((ny, cm.size), np.uint8)
            for k, s in enumerate(srcs):
                a[k] = s.read(1, window=win)[m]
                valid_y[k] += np.bincount(cm[a[k] > 0], minlength=NCELL)
            valid += np.bincount(cm[a[0] > 0], minlength=NCELL)
            cand = (a[:3] == 1).any(0)
            a, cm = a[:, cand], cm[cand]
            for i in range(0, cm.size, 400_000):
                x, cc = a[:, i:i + 400_000], cm[i:i + 400_000]
                base, p, f, sg, forest = classify(x)
                base_n += np.bincount(cc[base], minlength=NCELL)
                add_onsets(hist["persist"], cc, p)
                add_onsets(hist["persist_forest"], cc[forest], p[forest])
                add_onsets(hist["filtered"], cc, f)
                add_onsets(hist["single"], cc, sg)
                c90 = x[0] == 1
                xx, c3 = x[:, c90], cc[c90]
                later = np.zeros(c3.size, bool)
                for k in range(ny - 1, -1, -1):
                    conv = (xx[k] >= 2) & (xx[k] <= 4)
                    orig[k] += np.bincount(c3[conv], minlength=NCELL)
                    if k <= i22:
                        back[k] += np.bincount(c3[conv & later], minlength=NCELL)
                        later |= xx[k] == 1
        print(f"row {r0 + nr}/{h}  {time.time() - t0:.0f} s", flush=True)

    shape = (LAT.size, LON.size)
    den = np.where(valid > 0, valid, np.nan)
    no = len(OUT_YEARS)
    ds = xr.Dataset(coords={"year": OUT_YEARS, "lat": LAT, "lon": LON})
    for k in SHARES:
        ds[k] = (("year", "lat", "lon"), (np.cumsum(hist[k], 0)[:no] / den).reshape(no, *shape).astype("float32"))
    with np.errstate(invalid="ignore", divide="ignore"):
        o = orig / np.where(valid_y > 0, valid_y, np.nan)
    ds["orig"] = (("year", "lat", "lon"), o[:no].reshape(no, *shape).astype("float32"))
    ds["orig_n"] = (("year", "lat", "lon"), orig[:no].reshape(no, *shape))
    ds["orig_back"] = (("year", "lat", "lon"), back[:no].reshape(no, *shape))
    ds["valid_n"] = (("lat", "lon"), valid.reshape(shape))
    ds["base_crop"] = (("lat", "lon"), (base_n / den).reshape(shape).astype("float32"))
    ds.attrs["definition"] = f"cropland in >= 2 of 1990-1992; converted run to 2025 of >= {MIN_RUN} years; see clcd_persistent.py"
    out = GRID_DIR / "clcd_persistent.nc"
    ds.to_netcdf(out, encoding={k: {"zlib": True} for k in ds.data_vars})
    old = xr.open_dataset(GRID_DIR / "clcd_annual.nc").conv.sel(year=OUT_YEARS).values
    diff = np.abs(ds.orig.values - old)[:, valid.reshape(shape) > 0]
    print(f"wrote {out}; check against clcd_annual conv: max abs difference {np.nanmax(diff):.2e}", flush=True)


def selftest():
    n = len(YEARS)
    def px(s):
        return np.array(s + [s[-1]] * (n - len(s)), np.uint8)
    C, G, F = 1, 4, 2
    flick = [C] * 12 + [G] * 8 + [C] + [G] * 15
    a = np.stack([px([C] * n), px([C] * 10 + [G]), px(flick), px([C] * 32 + [G]), px([G] * n), px([C] * 31 + [F])], 1)
    base, p, f, s, forest = classify(a)
    assert list(p) == [n, 10, 21, n, n, 31], p
    assert list(s) == [n, 10, n, n, n, 31], s
    assert f[1] == 10 and f[2] == 12 and f[0] == n, f
    assert forest[5] and not forest[1]
    print("self-test passed")


if __name__ == "__main__":
    selftest()
    if "test" not in sys.argv:
        main()
