"""YRCC_LPLC annual land cover, 30 m, 1990-2022 (Zenodo 14066899), checked against the published MD5 sums."""
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import rasterio
from rasterio.windows import Window

OUT = Path(__file__).resolve().parent.parent / "data" / "yrcc_lplc"
REC = "https://zenodo.org/api/records/14066899"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def compress(src, dst):
    """Lossless tiled copy, read in strips (the originals are 1.4 GB each, uncompressed)."""
    tmp = dst.with_suffix(".part.tif")
    with rasterio.open(src) as r:
        prof = r.profile | {"driver": "GTiff", "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate", "zlevel": 6}
        with rasterio.open(tmp, "w", **prof) as w:
            for r0 in range(0, r.height, 512):
                win = Window(0, r0, r.width, min(512, r.height - r0))
                w.write(r.read(1, window=win), 1, window=win)
    src.unlink()
    tmp.rename(dst)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = json.loads(subprocess.run(["curl", "-sSL", REC], capture_output=True, check=True).stdout)
    for f in sorted(rec["files"], key=lambda x: x["key"]):
        if not f["key"].endswith(".zip"):
            continue
        y = int(f["key"][:4])
        dst = OUT / f"YRCC_{y}.tif"
        if dst.exists():
            continue
        z = OUT / f["key"]
        for attempt in range(1, 61):
            subprocess.run(["curl", "-sSL", "-C", "-", "--speed-limit", "2000", "--speed-time", "60", "-o", str(z), f["links"]["self"]])
            if z.exists() and md5(z) == f["checksum"].split(":")[1]:
                break
            if z.exists() and z.stat().st_size >= f["size"]:
                z.unlink()
            if attempt == 60:
                raise RuntimeError(f"{f['key']}: checksum never matched")
        with zipfile.ZipFile(z) as a:
            tifs = [n for n in a.namelist() if n.lower().endswith((".tif", ".tiff"))]
            assert len(tifs) == 1, (f["key"], a.namelist())
            tmp = dst.with_suffix(".part")
            with a.open(tifs[0]) as src, open(tmp, "wb") as d:
                shutil.copyfileobj(src, d, 1 << 22)
        compress(tmp, dst)
        z.unlink()
        print(y, round(dst.stat().st_size / 1e6), "MB", tifs[0], flush=True)


if __name__ == "__main__":
    main()
