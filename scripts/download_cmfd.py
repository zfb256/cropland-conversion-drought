"""Download CMFD v2.0 monthly forcing (1951-2024, 0.1 deg) from TPDC FTP with resume support."""
import sys
import time
from pathlib import Path

from tpdc_ftp import connect

OUT = Path(__file__).resolve().parent.parent / "data" / "cmfd" / "raw"
FILES = [f"/Data_forcing_01mo_010deg/{v}_CMFD_V0200_B-01_01mo_010deg_195101-202412.nc"
         for v in ("prec", "temp", "shum", "pres", "srad", "lrad", "wind")]
FILES += ["/Data_ancillary/elev_CMFD_V0200_B-00_fx_010deg.nc",
          "/Documentation/中国区域地面气象要素驱动数据集 2.0 版用户手册（第一稿）.pdf"]


def fetch(remote):
    target = OUT / remote.rsplit("/", 1)[-1]
    for attempt in range(1, 21):
        try:
            ftp = connect()
            ftp.voidcmd("TYPE I")
            size = ftp.size(remote)
            have = target.stat().st_size if target.exists() else 0
            if have == size:
                print(target.name, "complete", flush=True)
                ftp.quit()
                return
            with open(target, "ab") as fh:
                ftp.retrbinary(f"RETR {remote}", fh.write, blocksize=1 << 20, rest=have or None)
            ftp.quit()
        except Exception as e:
            print(f"{target.name} attempt {attempt}: {e}", file=sys.stderr, flush=True)
            time.sleep(30)
    print(target.name, "FAILED", flush=True)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, FILES))
