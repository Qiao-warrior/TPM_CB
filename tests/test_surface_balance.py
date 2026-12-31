import numpy as np
from asteroid_tpm.thermo import _solve_surface_vectorised
from asteroid_tpm.constants import STEFAN_BOLTZMANN

def test_surface_newton_residual():
    F = np.array([300.0, 120.0, 50.0])
    k = np.array([0.025, 0.01, 0.1])
    rho = np.full(3, 2000.0)
    cp = np.full(3, 800.0)
    eps = np.full(3, 0.95)
    dz = 0.001
    ts_old = np.array([250.0, 180.0, 300.0])
    t2 = np.array([245.0, 176.0, 295.0])
    ts = _solve_surface_vectorised(F, k, rho, cp, eps, dz, ts_old, t2)
    residual = F + (k / dz) * (t2 - ts) - eps * STEFAN_BOLTZMANN * ts ** 4
    assert np.all(np.abs(residual) < 1e-6)
    assert np.all(ts > 0)
