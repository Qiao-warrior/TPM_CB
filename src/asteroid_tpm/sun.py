"""Solar-direction time-series loading and resampling."""
from __future__ import annotations
import numpy as np


def prepare_solar_series(path, period: float, n_min_per_cycle: int = 650):
    """Read a TPM sun CSV and produce a uniform scan time grid.

    The series is interpolated to at least ``n_min_per_cycle`` samples per
    rotation when the CSV is coarser than ``period/n_min_per_cycle``.  The
    resulting grid is the one used by the reference scan configuration.
    """
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    t_csv = (data[:, 0] - data[0, 0]) * 86400.0
    r_csv = data[:, 1:4] * 1000.0
    t_total = float(t_csv[-1])
    dt_csv = float(np.median(np.diff(t_csv)))
    dt_target = period / n_min_per_cycle
    if dt_csv > dt_target:
        n_steps = int(np.floor(t_total / dt_target)) + 1
        t_sim = np.arange(n_steps, dtype=np.float64) * dt_target
        r_sim = np.column_stack([
            np.interp(t_sim, t_csv, r_csv[:, axis]) for axis in range(3)
        ])
    else:
        t_sim = t_csv
        r_sim = r_csv
    return t_sim, r_sim
