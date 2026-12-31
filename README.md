# asteroid-tpm

A Python implementation of a single-asteroid thermophysical model for
contact-binary neck studies.  The package is self-contained and uses NumPy,
SciPy and Numba; it does not call external compiled model code.

## Features

- OBJ triangle-mesh loading.
- Face centres, unit normals and areas.
- BVH-accelerated ray and segment queries.
- Face-to-face visibility graph with centre-point view factors.
- Solar self-shadowing over one rotation cycle, precomputed as masks.
- Direct solar, scattered-sunlight and thermal-infrared flux exchange.
- Explicit-Euler 1-D subsurface heat conduction with an insulated lower
  boundary and a damped-Newton radiative surface balance.
- Self-heating through the view-factor matrix.
- Time-series driver with last-cycle output and solar-grid resampling.
- Dynamic depth grids, including thermal-inertia scans.

## Quick start

```python
import numpy as np

from asteroid_tpm.mesh import load_shape_obj
from asteroid_tpm.bvh import build_bvh
from asteroid_tpm.sun import prepare_solar_series
from asteroid_tpm.visibility import build_face_visibility_graph, compute_sun_masks, Visibility
from asteroid_tpm.thermo import run_single_asteroid

shape = load_shape_obj("shape.obj")
bvh = build_bvh(shape.nodes[shape.faces])
graph = build_face_visibility_graph(shape, bvh)

times, sun = prepare_solar_series("sun.csv", period=14400.0)
n_phase = 650
sun_hat = sun[:n_phase] / np.linalg.norm(sun[:n_phase], axis=1)[:, None]
masks = compute_sun_masks(shape, bvh, sun_hat)
visibility = Visibility(graph, masks, 0.0, shape.scene_scale)

solution = run_single_asteroid(
    shape, visibility, times, sun,
    gamma=200.0, period=14400.0, n_phase=n_phase,
)
```

## Geometry-scan generation and repair

The geometry-scan tools are included under `tools/geometry_scan/`:

```text
tools/geometry_scan/
├── generate_full_grid.py
├── repair_degenerate_grid.py
└── requirements_geometry.txt
```

`generate_full_grid.py` builds the 4-D full-factorial contact-binary grid
(4 x 4 x 4 x 4 = 256 meshes) and writes `inputs/` plus `model_manifest.csv` under
the requested output root:

```bash
pip install -e .[geometry]
python tools/geometry_scan/generate_full_grid.py --root /path/to/geometry_scan_full
```

`repair_degenerate_grid.py` repairs meshes that are non-watertight or have
triangles below the final `ShapeModel` area threshold
`1e-10 * bounding_box_diagonal^2`.  It closes open meshes with `pymeshfix`,
then applies a small topology-preserving vertex perturbation to remove sliver
triangles without deleting faces and re-creating the same sliver.  The repaired
set is written to `inputs_repaired/`, with `model_manifest_repaired.csv` and
`repair_report.csv` next to the input manifest; original inputs are not
modified:

```bash
python tools/geometry_scan/repair_degenerate_grid.py --root /path/to/geometry_scan_full
```

The repair reports how many meshes were watertight before and after repair,
the number of degenerate faces, the face counts, the minimum area ratio, and
the volume change for every model.

## Scope

This release implements the single-asteroid production path used for the
parameter scans.  The following features are not included:

- binary mutual shadowing or mutual heating;
- hierarchical shapes, roughness and crater models;
- ephemeris propagation and thermal recoil forces or torques;
- observer-direction thermal-infrared observation models;
- implicit-Euler and Crank-Nicolson solvers.

## License

MIT.  See `LICENSE`.
