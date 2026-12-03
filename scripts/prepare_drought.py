"""CMFD precipitation, FAO-56 reference ET (monthly steps), SPI-3 and SPEI-3."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import gamma as G
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_products import basin_means
from grid import GRID_DIR, LAT, LON, PROC, ROOT

CMFD = ROOT / "data" / "cmfd" / "raw"
REF = (1961, 2020)
SCALE = 3
SIGMA = 4.903e-9  # MJ m-2 K-4 day-1


def read(var):
    f = next(CMFD.glob(f"{var}_CMFD_*_01mo_*.nc"))
    ds = xr.open_dataset(f)
    da = ds[list(ds.data_vars)[0]].sel(lat=slice(31.5, 42.5), lon=slice(94.5, 120.5)).load()
    return da.assign_coords(time=pd.to_datetime(da.time.values).to_period("M").to_timestamp())


def elevation():
    e = xr.open_dataset(CMFD / "elev_CMFD_V0200_B-00_fx_010deg.nc").elev.isel(time=0, drop=True)
    return e.sel(lat=slice(31.5, 42.5), lon=slice(94.5, 120.5)).load()


def extraterrestrial(lat, times):
    """FAO-56 daily extraterrestrial radiation (MJ m-2 day-1) on the 15th of each month."""
    j = xr.DataArray(times.dayofyear.values - times.day.values + 15, dims="time", coords={"time": times})
    phi = np.deg2rad(lat)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    dec = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))


def penman_monteith(temp, shum, pres, srad, wind):
    days = temp.time.dt.days_in_month
    t = temp - 273.15
    p = pres / 1000.0
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = np.minimum(shum * p / (0.622 + 0.378 * shum), es)
    delta = 4098 * es / (t + 237.3) ** 2
    gam = 0.000665 * p
    rs = 0.0864 * srad
    elev = elevation().reindex_like(temp.isel(time=0, drop=True), method="nearest", tolerance=0.01)
    rso = (0.75 + 2e-5 * elev) * extraterrestrial(temp.lat, pd.DatetimeIndex(temp.time.values))
    rnl = SIGMA * temp ** 4 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * np.clip(rs / rso, 0.3, 1.0) - 0.35)
    rn = (1 - 0.23) * rs - rnl
    u2 = wind * 4.87 / np.log(67.8 * 10 - 5.42)
    et0 = (0.408 * delta * rn + gam * 900 / (t + 273) * u2 * (es - ea)) / (delta + gam * (1 + 0.34 * u2))
    return (et0.clip(min=0) * days).rename("pet")


def rolling(x, k=SCALE):
    """k-month running sums along axis 0; the first k-1 months are NaN."""
    c = np.cumsum(np.nan_to_num(x), axis=0)
    out = np.full(x.shape, np.nan)
    out[k - 1:] = c[k - 1:] - np.concatenate([np.zeros((1,) + x.shape[1:]), c[:-k]], axis=0)
    bad = np.isnan(x).astype(int).cumsum(axis=0)
    nb = bad[k - 1:] - np.concatenate([np.zeros((1,) + x.shape[1:], int), bad[:-k]], axis=0)
    out[k - 1:][nb > 0] = np.nan
    return out


def spi(acc, months, ref):
    z = np.full(acc.shape, np.nan)
    for m in range(1, 13):
        sel = months == m
        r = acc[sel & ref]
        pos = np.where(r > 0, r, np.nan)
        q = np.mean(r <= 0, axis=0)
        mean = np.nanmean(pos, axis=0)
        a = np.log(mean) - np.nanmean(np.log(pos), axis=0)
        alpha = (1 + np.sqrt(1 + 4 * a / 3)) / (4 * a)
        beta = mean / alpha
        x = acc[sel]
        cdf = q + (1 - q) * gamma_dist.cdf(np.where(x > 0, x, 0), alpha, scale=beta)
        z[sel] = norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6))
    return z


def spei(acc, months, ref):
    """Generalized log-logistic fitted by L-moments (Hosking 1986), which allows either sign of skewness."""
    z = np.full(acc.shape, np.nan)
    for m in range(1, 13):
        sel = months == m
        r = np.sort(acc[sel & ref], axis=0)
        n = r.shape[0]
        i = np.arange(n).reshape((n,) + (1,) * (r.ndim - 1))
        b0 = r.mean(axis=0)
        b1 = (i / (n - 1) * r).mean(axis=0)
        b2 = (i * (i - 1) / ((n - 1) * (n - 2)) * r).mean(axis=0)
        l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
        k = -l3 / l2
        k = np.where(np.abs(k) < 1e-6, 1e-6, k)
        alpha = l2 * np.sin(k * np.pi) / (k * np.pi)
        xi = l1 - alpha * (1 / k - np.pi / np.sin(k * np.pi))
        x = acc[sel]
        arg = 1 - k * (x - xi) / alpha
        with np.errstate(invalid="ignore", divide="ignore"):
            y = -np.log(arg) / k
            cdf = 1 / (1 + np.exp(-y))
        cdf = np.where(arg > 0, cdf, np.where(k > 0, 1.0, 0.0))
        cdf = np.where(np.isnan(x), np.nan, cdf)
        z[sel] = norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6))
    return z


def indices(p, pet, times):
    months = times.month.values
    ref = (times.year.values >= REF[0]) & (times.year.values <= REF[1])
    return spi(rolling(p), months, ref), spei(rolling(p - pet), months, ref)


def main():
    prec = read("prec")
    days = prec.time.dt.days_in_month
    p = (prec * 86400 * days).rename("p")
    temp = read("temp")
    pet = penman_monteith(temp, read("shum"), read("pres"), read("srad"), read("wind"))
    times = pd.DatetimeIndex(p.time.values)

    pv, w = basin_means(p, "lat", "lon")
    ev, _ = basin_means(pet, "lat", "lon", w)
    tv, _ = basin_means(temp - 273.15, "lat", "lon", w)
    rows = []
    for bid in pv:
        si, se = indices(pv[bid], ev[bid], times)
        rows.append(pd.DataFrame({"basin": bid, "date": times, "p": pv[bid], "pet": ev[bid],
                                  "temp": tv[bid], "spi3": si, "spei3": se}))
    df = pd.concat(rows).sort_values(["basin", "date"])
    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / "drought_basin_monthly.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"wrote {out}: {df.basin.nunique()} basins, {times.min():%Y-%m} to {times.max():%Y-%m}")

    sub = dict(lat=LAT, lon=LON)
    pg, eg, tg = (x.sel(sub, method="nearest").values.astype("float64") for x in (p, pet, temp - 273.15))
    si, se = indices(pg, eg, times)
    ds = xr.Dataset({"p": (("time", "lat", "lon"), pg), "pet": (("time", "lat", "lon"), eg),
                     "temp": (("time", "lat", "lon"), tg), "spi3": (("time", "lat", "lon"), si),
                     "spei3": (("time", "lat", "lon"), se)},
                    coords={"time": times, "lat": LAT, "lon": LON})
    for k, (u, n) in {"p": ("mm month-1", "precipitation"), "pet": ("mm month-1", "FAO-56 reference evapotranspiration"),
                      "temp": ("degC", "air temperature"), "spi3": ("1", "SPI-3"), "spei3": ("1", "SPEI-3")}.items():
        ds[k].attrs = {"units": u, "long_name": n}
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    gout = GRID_DIR / "drought_monthly.nc"
    ds.to_netcdf(gout, encoding={k: {"zlib": True, "complevel": 4, "dtype": "float32"} for k in ds.data_vars})
    print(f"wrote {gout}")


if __name__ == "__main__":
    main()
