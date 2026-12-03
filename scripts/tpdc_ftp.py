"""FTP access to TPDC using credentials from ~/.tpdc_ftp (key = value lines); never prints them."""
import ftplib
from pathlib import Path


def connect():
    cfg = {}
    for line in (Path.home() / ".tpdc_ftp").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    ftp = ftplib.FTP()
    ftp.encoding = "utf-8"
    ftp.connect(cfg["host"], int(cfg.get("port", 21)), timeout=120)
    ftp.login(cfg["user"], cfg["password"])
    ftp.set_pasv(True)
    return ftp


if __name__ == "__main__":
    import sys

    ftp = connect()
    lines = []
    ftp.retrlines("LIST " + (sys.argv[1] if len(sys.argv) > 1 else "/"), lines.append)
    print("\n".join(lines))
    ftp.quit()
