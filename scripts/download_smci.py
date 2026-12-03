"""SMCI1.0 soil moisture, 0.1 degree, 10-100 cm, daily to monthly means, 2000-2022; credentials in ~/.tpdc_smci_ftp."""
import ftplib
import sys
import time
import zipfile
from pathlib import Path

import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "smci"
TMP = OUT / "_tmp"
LAYERS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
YEARS = range(2000, 2023)


def connect():
    cfg = {}
    for line in (Path.home() / ".tpdc_smci_ftp").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    ftp = ftplib.FTP()
    ftp.encoding = "utf-8"
    ftp.connect(cfg["host"], int(cfg.get("port", 21)), timeout=300)
    ftp.login(cfg["user"], cfg["password"])
    ftp.set_pasv(True)
    return ftp


def get(remote, local, tries=30):
    for attempt in range(1, tries + 1):
        try:
            ftp = connect()
            ftp.voidcmd("TYPE I")
            size = ftp.size(remote)
            have = local.stat().st_size if local.exists() else 0
            if have < size:
                with open(local, "ab") as fh:
                    ftp.retrbinary(f"RETR {remote}", fh.write, blocksize=1 << 20, rest=have or None)
            ftp.quit()
            if local.stat().st_size == size:
                return local
        except ftplib.all_errors as e:
            print(f"{local.name}: {type(e).__name__}, retry {attempt}", flush=True)
            time.sleep(min(20 * attempt, 300))
    raise RuntimeError(f"failed: {remote}")


def one(layer, year):
    dst = OUT / f"smci_{layer}cm_{year}_monthly.nc"
    if dst.exists():
        return
    z = get(f"/SMCI_9km/{layer}cm/SMCI_9km_{year}_{layer}cm.zip", TMP / f"SMCI_9km_{year}_{layer}cm.zip")
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if n.endswith(".nc")]
        zf.extractall(TMP, members=names)
    parts = []
    for n in names:
        with xr.open_dataset(TMP / n) as ds:
            lat = ds.lat
            sub = ds.SMCI.sel(lat=slice(42, 32) if lat[0] > lat[-1] else slice(32, 42), lon=slice(95, 120)).load()
        parts.append(sub)
        (TMP / n).unlink()
    da = xr.concat(parts, dim="time").sortby("time") if len(parts) > 1 else parts[0]
    m = da.resample(time="MS").mean()
    m.attrs = {"units": "as distributed (volumetric soil moisture)", "source": "SMCI1.0 0.1 degree", "layer_cm": layer}
    m.rename("sm").to_dataset().to_netcdf(dst, encoding={"sm": {"zlib": True, "dtype": "float32"}})
    z.unlink()
    print(layer, year, "ok", dict(m.sizes), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    layers = [int(a) for a in sys.argv[1:]] or LAYERS
    for layer in layers:
        for year in YEARS:
            one(layer, year)
