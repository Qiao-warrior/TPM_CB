# Architecture

```text
src/asteroid_tpm/
├── constants.py    physical constants and solver tolerances
├── mesh.py         OBJ loading, face centres, normals, areas
├── bvh.py          BVH construction, ray/segment queries, illumination masks
├── visibility.py   visibility graph, view factors, self-heating operator
├── thermo.py       thermo/grid parameters, explicit solver, time loop
└── sun.py          solar time-series loading and resampling

tools/geometry_scan/
├── generate_full_grid.py
├── repair_degenerate_grid.py
└── requirements_geometry.txt
```

## Main data flow

1. `mesh.load_shape_obj` reads an OBJ mesh and computes per-face geometry.
2. `bvh.build_bvh` builds an acceleration structure for triangle queries.
3. `visibility.build_face_visibility_graph` constructs the view-factor matrix.
4. `visibility.compute_sun_masks` computes self-shadow masks for one rotation.
5. `thermo.run_single_asteroid` advances temperatures with the explicit Euler
   scheme, the surface energy balance and the radiative exchange terms.
6. The returned `TPMSolution` contains the last-cycle surface and subsurface
   temperature arrays.

## Scope

The implementation focuses on the single-asteroid explicit-Euler path.  The
public API is deliberately small; additional solvers or binary-body physics can
be added as separate modules without changing the current one.
