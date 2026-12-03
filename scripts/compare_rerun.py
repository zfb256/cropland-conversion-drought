"""Compare results/ with an earlier copy: python scripts/compare_rerun.py <folder>"""
import sys
from pathlib import Path

import pandas as pd

new, old = Path(__file__).resolve().parent.parent / "results", Path(sys.argv[1])
start = old.stat().st_ctime
done = [f for f in sorted(new.glob("*.csv")) if f.stat().st_mtime > start]
for f in done:
    if not (old / f.name).exists():
        print(f.name, "NOT IN COPY")
        continue
    a, b = pd.read_csv(f), pd.read_csv(old / f.name)
    if a.shape != b.shape or list(a) != list(b):
        print(f.name, "SHAPE", a.shape, b.shape)
        continue
    n = a.select_dtypes("number").columns
    d = (a[n] - b[n]).abs().max()
    same = a[n].isna().equals(b[n].isna()) and a.drop(columns=n).equals(b.drop(columns=n))
    print(f.name, "identical" if same and not d.max() > 0 else f"DIFFERENT: max {d.max():.2e}, text and missing values equal: {same}")
print(len(done), "files rewritten; not rewritten:", [f.name for f in sorted(new.glob("*.csv")) if f not in done])
