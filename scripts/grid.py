"""Common 0.1 degree analysis grid (cell centres, 32-42N, 95-120E) shared by the gridded inputs."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
GRID_DIR = PROC / "grid"

LAT = np.round(np.arange(41.95, 32.0, -0.1), 2)  # north to south, 100 rows
LON = np.round(np.arange(95.05, 120.0, 0.1), 2)  # west to east, 250 columns
RES = 0.1


def cell_index(lat, lon):
    """Row and column of the grid cell containing each point; -1 outside the grid."""
    iy = np.floor((42.0 - np.asarray(lat)) / RES).astype(np.int64)
    ix = np.floor((np.asarray(lon) - 95.0) / RES).astype(np.int64)
    ok = (iy >= 0) & (iy < LAT.size) & (ix >= 0) & (ix < LON.size)
    return np.where(ok, iy, -1), np.where(ok, ix, -1)
