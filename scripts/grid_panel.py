"""Cell-year panel of background-month anomalies and drought-month responses, moving or fixed baseline."""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely import contains_xy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import GRID_DIR, LAT, LON, PROC, ROOT

THRESH, K, MIN_CROP = -1.0, 5, 0.05
REF = (1982, 2020)
FIXED = (2000, 2004)  # before every onset that enters the common 2002-2022 sample
SD_FIXED = (2000, 2020)
YEARS = (1982, 2022)
GROW = np.arange(4, 11)
VARS = ["ndvi", "sif", "sm", "sms", "e", "etr", "cci", "ssebop", "lst", "pml", "pml_etr", "smci10", "smci50", "smci100"]
SMCI_LAYERS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
VARS += [f"smci{l}" for l in SMCI_LAYERS if f"smci{l}" not in VARS] + ["p", "pet", "spei", "et", "pml_ec", "pml_es", "s_gleam", "ei"] + (["ndvi250", "evi250", "lai500"] if (GRID_DIR / "modis_veg_monthly.nc").exists() else [])


def monthly(times, da):
    """Place a (time, lat, lon) DataArray on the common monthly axis."""
    da = da.assign_coords(time=pd.to_datetime(da.time.values).to_period("M").to_timestamp())
    return da.reindex(time=times).values.astype("float32")


def gleam(var, times):
    files = sorted((ROOT / "data" / "gleam" / var).glob(f"{var}_*_yrb.nc"))
    da = xr.open_mfdataset(files, combine="by_coords")[var].load()
    assert np.allclose(da.lat.values, LAT, atol=1e-3) and np.allclose(da.lon.values, LON, atol=1e-3)
    da = da.assign_coords(lat=LAT, lon=LON)
    return monthly(times, da)


def esacci(times):
    """ESA CCI satellite surface soil moisture (0.25 degree), assigned to 0.1 degree cells by nearest centre."""
    files = sorted((ROOT / "data" / "esacci_sm").glob("esacci_sm_*_monthly.nc"))
    if not files:
        return np.full((len(times), LAT.size, LON.size), np.nan, "float32")
    da = xr.open_mfdataset(files, combine="by_coords").sm.load().sortby("lat", ascending=False)
    return monthly(times, da.interp(lat=LAT, lon=LON, method="nearest"))


def ssebop(times):
    """USGS SSEBop thermal-based actual ET (about 1 km), averaged to 0.1 degree cells by cell membership."""
    import rasterio
    files = sorted((ROOT / "data" / "ssebop").glob("ssebop_*_yrb.tif"))
    out = np.full((len(times), LAT.size, LON.size), np.nan, "float32")
    if not files:
        return out
    tindex = {t: i for i, t in enumerate(times)}
    iy = ix = None
    for f in files:
        ym = f.stem.split("_")[1]
        t = tindex.get(pd.Timestamp(int(ym[:4]), int(ym[4:6]), 1))
        if t is None:
            continue
        with rasterio.open(f) as r:
            a = r.read(1).astype("float32")
            if r.nodata is not None:
                a[a == r.nodata] = np.nan
            if iy is None:
                lat = r.transform.f + (np.arange(r.height) + 0.5) * r.transform.e
                lon = r.transform.c + (np.arange(r.width) + 0.5) * r.transform.a
                iy = np.floor((42.0 - lat) / 0.1).astype(int)
                ix = np.floor((lon - 95.0) / 0.1).astype(int)
                oky, okx = (iy >= 0) & (iy < LAT.size), (ix >= 0) & (ix < LON.size)
                flat = (iy[oky][:, None] * LON.size + ix[okx][None, :]).ravel()
        v = a[np.ix_(oky, okx)].ravel()
        ok = np.isfinite(v)
        s = np.bincount(flat[ok], v[ok], LAT.size * LON.size)
        n = np.bincount(flat[ok], minlength=LAT.size * LON.size)
        out[t] = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(LAT.size, LON.size)
    return out


def modis_lst(times):
    """MODIS MOD11C3 daytime LST (K), 2 x 2 mean of the 0.05 degree cells to 0.1 degree."""
    import rasterio
    out = np.full((len(times), LAT.size, LON.size), np.nan, "float32")
    tindex = {t: i for i, t in enumerate(times)}
    for f in sorted((ROOT / "data" / "modis_lst").glob("lst_*_yrb.tif")):
        ym = f.stem.split("_")[1]
        t = tindex.get(pd.Timestamp(int(ym[:4]), int(ym[4:6]), 1))
        if t is None:
            continue
        with rasterio.open(f) as r:
            a = r.read(1).astype("float32")
        a = np.where(a > 0, a * 0.02, np.nan)
        out[t] = np.nanmean(a.reshape(LAT.size, 2, LON.size, 2), axis=(1, 3))
    return out


def pml(var, times):
    """PML-V2.2a monthly ET component (mm per month) on the 0.1 degree grid."""
    files = sorted((ROOT / "data" / "pml").glob(f"pml_{var}_*_monthly_yrb.nc"))
    if not files:
        return np.full((len(times), LAT.size, LON.size), np.nan, "float32")
    da = xr.open_mfdataset(files, combine="by_coords")[var].load().rename(latitude="lat", longitude="lon")
    da = da.assign_coords(lat=np.round(da.lat.values, 2), lon=np.round(da.lon.values, 2)).reindex(lat=LAT, lon=LON)
    return monthly(times, da)


def smci(layer, times):
    """SMCI1.0 soil moisture (stored x 1000, centres on whole tenths), bilinear to the 0.1 degree cell centres."""
    files = sorted((ROOT / "data" / "smci").glob(f"smci_{layer}cm_*_monthly.nc"))
    if not files:
        return np.full((len(times), LAT.size, LON.size), np.nan, "float32")
    da = xr.concat([xr.open_dataset(f).sm.load() for f in files], dim="time").sortby("time")
    da = da.isel(time=~pd.Index(da.time.values).duplicated()) / 1000.0
    return monthly(times, da.interp(lat=LAT, lon=LON))


def fixed_anom(a, dry, months, years):
    clean = np.where(dry, np.nan, a)
    base = np.full_like(a, np.nan)
    sd = np.full_like(a, np.nan)
    inb = (years >= FIXED[0]) & (years <= FIXED[1])
    ins = (years >= SD_FIXED[0]) & (years <= SD_FIXED[1])
    for m in range(1, 13):
        sel = months == m
        n = np.isfinite(clean[sel & inb]).sum(0)
        base[sel] = np.where(n >= 2, np.nanmean(clean[sel & inb], axis=0), np.nan)
        sd[sel] = np.nanstd(a[sel & ins], axis=0, ddof=1)
    return (a - base) / sd


def moving_anom(a, dry, months, years):
    clean = np.where(dry, np.nan, a)
    total = np.zeros_like(a)
    count = np.zeros(a.shape, np.int16)
    for k in range(1, K + 1):
        s = np.full_like(a, np.nan)
        s[12 * k:] = clean[:-12 * k]
        ok = np.isfinite(s)
        total += np.where(ok, s, 0)
        count += ok
    base = np.where(count >= 2, total / np.maximum(count, 1), np.nan)
    ref = (years >= REF[0]) & (years <= REF[1])
    sd = np.full_like(a, np.nan)
    for m in range(1, 13):
        sel = months == m
        sd[sel] = np.nanstd(a[sel & ref], axis=0, ddof=1)
    return (a - base) / sd


def basin_mask():
    shp = sorted((ROOT / "data" / "hydromlyr" / "0_basin_boundary").glob("*.shp"))
    geom = pd.concat([gpd.read_file(p) for p in shp]).to_crs(4326).union_all()
    xx, yy = np.meshgrid(LON, LAT)
    return contains_xy(geom, xx, yy)


def main(baseline="moving", tag="", thresh=None, adjacent=True):
    times = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[1]}-12-01", freq="MS")
    months, years = times.month.values, times.year.values
    dr = xr.open_dataset(GRID_DIR / "drought_monthly.nc")
    spei = monthly(times, dr.spei3)
    dry = spei <= (THRESH if thresh is None else thresh)
    data = {
        "ndvi": monthly(times, xr.open_dataset(GRID_DIR / "ndvi_monthly.nc").ndvi),
        "sif": monthly(times, xr.open_dataset(GRID_DIR / "gosif_monthly.nc").sif),
        "sm": gleam("SMrz", times),
        "sms": gleam("SMs", times),
    }
    e, et = gleam("E", times), gleam("Et", times)
    data["e"] = e
    data["et"] = et
    data["s_gleam"] = gleam("S", times)  # GLEAM evaporative stress factor (vegetation and soil-moisture constraint)
    data["ei"] = gleam("Ei", times)  # GLEAM interception loss
    if (GRID_DIR / "modis_veg_monthly.nc").exists():  # MODIS 250 m NDVI/EVI and 500 m LAI (gee_vegetation.py), April-October
        mv = xr.open_dataset(GRID_DIR / "modis_veg_monthly.nc")
        for v in ["ndvi250", "evi250", "lai500"]:
            data[v] = monthly(times, mv[v])
    data["etr"] = np.where(e > 1, et / np.where(e > 1, e, 1), np.nan)
    data["cci"] = esacci(times)
    data["ssebop"] = ssebop(times)
    data["lst"] = modis_lst(times)
    pet_, pec = pml("ET", times), pml("Ec", times)
    data["pml"] = pet_
    data["pml_ec"] = pec
    data["pml_es"] = pml("Es", times)
    data["pml_etr"] = np.where(pet_ > 1, pec / np.where(pet_ > 1, pet_, 1), np.nan)
    for layer in SMCI_LAYERS:
        data[f"smci{layer}"] = smci(layer, times)
    data["p"] = monthly(times, dr.p)
    data["pet"] = monthly(times, dr.pet)
    data["spei"] = spei
    f = fixed_anom if baseline == "fixed" else moving_anom
    anom = {v: f(a, dry, months, years) for v, a in data.items()}
    print("anomalies done", flush=True)

    near = dry.copy()
    if adjacent:
        near[1:] |= dry[:-1]
        near[:-1] |= dry[1:]
    grow = np.isin(months, GROW)
    lc = xr.open_dataset(GRID_DIR / "clcd_annual.nc")
    crop90 = lc.crop.sel(year=1990).values
    keep = basin_mask() & (crop90 >= MIN_CROP)
    iy, ix = np.nonzero(keep)
    block = (iy // 10) * 100 + (ix // 10)  # 1 x 1 degree blocks for clustering

    rows = []
    for y in range(YEARS[0], YEARS[1] + 1):
        t = (years == y) & grow
        d = dry[t][:, iy, ix]
        bgm = ~near[t][:, iy, ix]
        nd, nb = d.sum(0), bgm.sum(0)
        s = spei[t][:, iy, ix]
        with np.errstate(invalid="ignore", divide="ignore"):
            inten = np.where(nd > 0, np.where(d, -s, 0).sum(0) / np.maximum(nd, 1), np.nan)
        conv = lc.conv.sel(year=y).values[iy, ix] if y >= 1990 and y in lc.year.values else (
            np.zeros(iy.size) if y < 1990 else np.full(iy.size, np.nan))
        rec = {"cell": iy * LON.size + ix, "block": block, "year": y, "lat": LAT[iy], "lon": LON[ix],
               "crop90": crop90[iy, ix], "conv": conv, "n_dry": nd, "n_bg": nb, "intensity": inten}
        for v in VARS:
            a = anom[v][t][:, iy, ix]
            with np.errstate(invalid="ignore"):
                rec[f"{v}_dry"] = np.nanmean(np.where(d, a, np.nan), axis=0)
                rec[f"{v}_bg"] = np.nanmean(np.where(bgm, a, np.nan), axis=0)
        rows.append(pd.DataFrame(rec))
    p = pd.concat(rows, ignore_index=True)
    for v in VARS:
        p[f"{v}_d"] = p[f"{v}_dry"] - p[f"{v}_bg"]
    out = PROC / (f"grid_panel_{tag}.parquet" if tag else "grid_panel.parquet")
    p.to_parquet(out, index=False)
    print(f"wrote {out}: {p.cell.nunique()} cells, {len(p)} cell-years, "
          f"{int((p.n_dry > 0).sum())} with drought months")


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=["moving", "fixed"], default="moving")
    ap.add_argument("--tag", default="")
    ap.add_argument("--thresh", type=float, default=None, help="SPEI-3 drought threshold (default -1)")
    ap.add_argument("--keep-adjacent", action="store_true", help="count months next to drought as background")
    a = ap.parse_args()
    main(a.baseline, a.tag, a.thresh, not a.keep_adjacent)
