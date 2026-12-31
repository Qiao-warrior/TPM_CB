"""Physical and numerical constants used by the Python TPM implementation."""

SOLAR_CONST = 1366.0                 # Solar irradiance at 1 au [W m-2]
STEFAN_BOLTZMANN = 5.670374419e-8    # Stefan-Boltzmann constant [W m-2 K-4]
AU_M = 149597870700.0                # IAU 2012 astronomical unit [m]

SURFACE_NEWTON_MAXITER = 50
SURFACE_NEWTON_TOL_T = 1e-10
SURFACE_NEWTON_TOL_F = 1e-8
SURFACE_MAX_BACKTRACK = 25
SURFACE_TEMPERATURE_FLOOR = 1.0
