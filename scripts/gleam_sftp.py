"""SFTP access to GLEAM using credentials from ~/.gleam_sftp (key = value lines); never prints them."""
import stat
import sys
from pathlib import Path

import paramiko


def connect():
    cfg = {}
    for line in (Path.home() / ".gleam_sftp").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    host = cfg["host"].replace("sftp://", "").strip("/")
    transport = paramiko.Transport((host, int(cfg.get("port", 22))))
    transport.connect(username=cfg["user"], password=cfg["password"])
    return paramiko.SFTPClient.from_transport(transport), transport


def walk(sftp, path, depth):
    for e in sorted(sftp.listdir_attr(path), key=lambda e: e.filename):
        full = f"{path.rstrip('/')}/{e.filename}"
        if stat.S_ISDIR(e.st_mode):
            print("[D]", full)
            if depth > 1:
                walk(sftp, full, depth - 1)
        else:
            print(f"    {e.st_size / 1e6:9.1f} MB  {full}")


if __name__ == "__main__":
    sftp, t = connect()
    walk(sftp, sys.argv[1] if len(sys.argv) > 1 else ".", int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    t.close()
