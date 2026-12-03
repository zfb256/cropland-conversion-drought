"""Resumable HTTP download with curl: aborts a stalled transfer (<10 kB/s for 2 min) and resumes it."""
import subprocess
import time
from pathlib import Path


def fetch(url, dst, tries=50, netrc=False):
    dst = Path(dst)
    cmd = ["curl", "-fsSL", "-C", "-", "--connect-timeout", "60",
           "--speed-limit", "10000", "--speed-time", "120", "-o", str(dst)]
    if netrc:
        jar = dst.parent / ".cookies"
        cmd += ["--netrc-file", str(Path.home() / ".netrc"), "-c", str(jar), "-b", str(jar)]
    for attempt in range(1, tries + 1):
        r = subprocess.run(cmd + [url])
        if r.returncode == 0:
            return dst
        print(f"{dst.name}: curl exit {r.returncode}, retry {attempt}", flush=True)
        time.sleep(min(30 * attempt, 300))
    raise RuntimeError(f"download failed: {url}")
