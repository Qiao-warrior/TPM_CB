"""Single-asteroid 1-D thermophysical model with explicit Euler conduction."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from .constants import (
    SOLAR_CONST, STEFAN_BOLTZMANN, AU_M,
    SURFACE_NEWTON_MAXITER, SURFACE_NEWTON_TOL_T, SURFACE_NEWTON_TOL_F,
    SURFACE_MAX_BACKTRACK, SURFACE_TEMPERATURE_FLOOR,
)
from .mesh import Shape
from .visibility import Visibility


@dataclass
class ThermoParams:
    conductivity: np.ndarray
    density: np.ndarray
    heat_capacity: np.ndarray
    reflectance_vis: np.ndarray
    reflectance_ir: np.ndarray
    emissivity: np.ndarray

    @classmethod
    def uniform(cls, conductivity, density, heat_capacity, reflectance_vis,
                reflectance_ir, emissivity, n_face):
        return cls(
            np.full(n_face, conductivity, dtype=np.float64),
            np.full(n_face, density, dtype=np.float64),
            np.full(n_face, heat_capacity, dtype=np.float64),
            np.full(n_face, reflectance_vis, dtype=np.float64),
            np.full(n_face, reflectance_ir, dtype=np.float64),
            np.full(n_face, emissivity, dtype=np.float64),
        )


@dataclass
class GridParams:
    z_max: float
    n_depth: int
    dz: float


@dataclass
class TPMSolution:
    times: np.ndarray
    surface_temperature: np.ndarray       # (n_face, n_time)
    subsurface_temperature: np.ndarray    # (n_face, n_depth, n_time)
    depth_nodes: np.ndarray
    n_face: int


def _default_grid(gamma: float, rho: float, cp: float, period: float) -> GridParams:
    l_s = gamma / (rho * cp) * np.sqrt(period / np.pi)
    z_max = 8.0 * l_s
    dz = l_s / 7.0
    n_depth = 57
    return GridParams(z_max, n_depth, dz)


def _solve_surface_vectorised(
    f_abs, k, rho, cp, eps, dz, ts_old, t2,
):
    """Damped Newton for F_abs + k(T2-Ts)/dz - eps*sigma*Ts^4 = 0.

    The surface balance is independent for each face in the explicit scheme.
    This is a vectorised damped Newton iteration for the explicit Euler path.
    """
    ts = np.array(ts_old, dtype=np.float64, copy=True)
    ts[ts < 0.0] = SURFACE_TEMPERATURE_FLOOR
    epssigma = eps * STEFAN_BOLTZMANN
    f = f_abs + (k / dz) * (t2 - ts) - epssigma * ts**4
    for _ in range(SURFACE_NEWTON_MAXITER):
        df = -k / dz - 4.0 * epssigma * ts**3
        t_scale = np.maximum(np.abs(ts), 1.0)
        f_scale = np.maximum.reduce([
            np.abs(f_abs),
            epssigma * t_scale**4,
            np.abs((k / dz) * (t2 - ts)),
            epssigma * np.abs(ts**4),
            np.ones_like(ts),
        ])
        rel_f = np.abs(f) / f_scale
        delta = -f / df
        rel_t = np.abs(delta) / np.maximum(np.abs(ts + delta), t_scale)
        converged = (rel_f < SURFACE_NEWTON_TOL_F) & (rel_t < SURFACE_NEWTON_TOL_T)
        if np.all(converged):
            return ts
        active = ~converged
        # Backtracking line search, first accepted alpha per face.
        accepted = np.zeros_like(active)
        for backtrack in range(SURFACE_MAX_BACKTRACK + 1):
            alpha = 2.0**(-backtrack)
            candidate = ts + alpha * delta
            valid = active & (~accepted) & np.isfinite(candidate) & (candidate > 0.0)
            if not np.any(valid):
                continue
            fc = f_abs + (k / dz) * (t2 - candidate) - epssigma * candidate**4
            ok = valid & np.isfinite(fc) & (np.abs(fc) <= np.abs(f))
            if np.any(ok):
                ts[ok] = candidate[ok]
                f[ok] = fc[ok]
                accepted[ok] = True
            if np.all(accepted[active]):
                break
        if not np.all(accepted[active]):
            raise RuntimeError("surface Newton line search failed")
    # Final convergence check.
    df = -k / dz - 4.0 * epssigma * ts**3
    t_scale = np.maximum(np.abs(ts), 1.0)
    f_scale = np.maximum.reduce([
        np.abs(f_abs),
        epssigma * t_scale**4,
        np.abs((k / dz) * (t2 - ts)),
        epssigma * np.abs(ts**4),
        np.ones_like(ts),
    ])
    delta = -f / df
    rel_f = np.abs(f) / f_scale
    rel_t = np.abs(delta) / np.maximum(np.abs(ts + delta), t_scale)
    if np.all((rel_f < SURFACE_NEWTON_TOL_F) & (rel_t < SURFACE_NEWTON_TOL_T)):
        return ts
    raise RuntimeError("surface Newton did not converge")


def run_single_asteroid(
    shape: Shape,
    visibility: Visibility,
    sun_times: np.ndarray,
    sun_vectors: np.ndarray,
    *,
    gamma: float,
    period: float,
    initial_temperature: float = 200.0,
    rho: float = 2000.0,
    cp: float = 800.0,
    reflectance_vis: float = 0.05,
    reflectance_ir: float = 0.0,
    emissivity: float = 0.95,
    n_phase: int | None = None,
    with_self_shadowing: bool = True,
    with_self_heating: bool = True,
    n_output_cycles: int = 1,
    store_float32: bool = True,
) -> TPMSolution:
    """Run the explicit-Euler TPM for repeated periodic solar data.

    Parameters
    ----------
    sun_times, sun_vectors
        Solar time series.  ``sun_vectors`` are in the body-fixed frame and have
        units of metres.  The time series is assumed to repeat with ``period``.
    n_phase
        Number of time samples in one rotation cycle.  If omitted, it is
        inferred from ``period`` and the mean time step.
    """
    times = np.asarray(sun_times, dtype=np.float64)
    sun = np.asarray(sun_vectors, dtype=np.float64)
    if times.ndim != 1 or sun.shape != (times.size, 3):
        raise ValueError("sun_times must be 1-D and sun_vectors must be (n_time, 3)")
    if times.size < 2:
        raise ValueError("at least two solar samples are required")
    dt = float(np.median(np.diff(times)))
    if n_phase is None:
        n_phase = int(round(period / dt))
    n_phase = int(n_phase)
    if n_phase <= 0:
        raise ValueError("n_phase must be positive")
    if sun.shape[0] < n_phase:
        raise ValueError("solar data shorter than one rotation cycle")
    n_face = shape.n_faces
    n_depth = 57
    grid = _default_grid(gamma, rho, cp, period)
    k_value = gamma**2 / (rho * cp)
    thermo = ThermoParams.uniform(
        k_value, rho, cp, reflectance_vis, reflectance_ir, emissivity, n_face,
    )
    alpha = thermo.conductivity / (thermo.density * thermo.heat_capacity)
    lam = alpha * dt / grid.dz**2
    if np.any(lam >= 0.5):
        raise ValueError(
            "explicit Euler is unstable: max(lambda) = "
            f"{float(np.max(lam)):.6g} must be < 0.5"
        )

    # Normalise solar vectors and compute the flux scale at each time.
    r_norm = np.linalg.norm(sun, axis=1)
    sun_hat = sun / r_norm[:, None]
    solar_flux = SOLAR_CONST / (r_norm / AU_M) ** 2
    n_phase = min(n_phase, sun.shape[0])
    masks = visibility.sun_masks[:n_phase]

    # Output: last n_output_cycles of the integration, including both ends.
    t_end = times[-1]
    output_mask = times >= (t_end - n_output_cycles * period)
    output_indices = np.nonzero(output_mask)[0]
    n_output = output_indices.size
    surface_out = np.empty((n_face, n_output), dtype=np.float64)
    subsurface_out = np.empty(
        (n_face, n_depth, n_output), dtype=np.float32 if store_float32 else np.float64
    )

    T = np.full((n_depth, n_face), float(initial_temperature), dtype=np.float64)
    graph: csr_matrix = visibility.graph
    epssigma = emissivity * STEFAN_BOLTZMANN
    out_pos = 0

    for i_time in range(times.size):
        s = sun_hat[i_time]
        # Direct solar flux, with precomputed self-shadow masks for the phase.
        cos_inc = shape.face_normals @ s
        mask = masks[i_time % n_phase] if with_self_shadowing else np.ones(n_face, dtype=bool)
        f_sun = solar_flux[i_time] * np.maximum(cos_inc, 0.0) * mask

        if with_self_heating:
            f_scat = graph @ (thermo.reflectance_vis * f_sun)
            f_rad = graph @ (epssigma * T[0, :] ** 4)
        else:
            f_scat = np.zeros(n_face, dtype=np.float64)
            f_rad = np.zeros(n_face, dtype=np.float64)

        f_abs = (
            (1.0 - thermo.reflectance_vis) * f_sun
            + (1.0 - thermo.reflectance_vis) * f_scat
            + (1.0 - thermo.reflectance_ir) * f_rad
        )

        if out_pos < n_output and i_time == output_indices[out_pos]:
            surface_out[:, out_pos] = T[0, :]
            subsurface_out[:, :, out_pos] = T.T
            out_pos += 1

        if i_time == times.size - 1:
            break

        # Explicit Euler: interior nodes, insulated lower ghost node, then
        # the surface energy-balance solve using the already updated T[1].
        # The lower-boundary update must use the old bottom two nodes, so save
        # them before the in-place interior update.
        old_bottom = T[-1, :].copy()
        old_bottom_next = T[-2, :].copy()
        T[1:-1, :] = (
            (1.0 - 2.0 * lam) * T[1:-1, :]
            + lam * (T[2:, :] + T[:-2, :])
        )
        T[-1, :] = old_bottom + 2.0 * lam * (old_bottom_next - old_bottom)
        T[0, :] = _solve_surface_vectorised(
            f_abs, thermo.conductivity, thermo.density, thermo.heat_capacity,
            thermo.emissivity, grid.dz, T[0, :], T[1, :],
        )

    depth_nodes = np.arange(n_depth, dtype=np.float64) * grid.dz
    return TPMSolution(
        times=times[output_indices],
        surface_temperature=surface_out,
        subsurface_temperature=subsurface_out,
        depth_nodes=depth_nodes,
        n_face=n_face,
    )
