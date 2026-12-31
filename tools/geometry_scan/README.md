# Geometry-scan tools

- `generate_full_grid.py` generates the 4×4×4×4=256 contact-binary geometry
  models and writes `inputs/` plus `model_manifest.csv` under `--root`.
- `repair_degenerate_grid.py` repairs non-watertight meshes and removes sliver
  triangles below the relative area threshold
  `1e-10 * bounding_box_diagonal^2`.  It writes `inputs_repaired/`,
  `model_manifest_repaired.csv`, and `repair_report.csv`; original inputs are
  left unchanged.

```bash
python generate_full_grid.py --root /path/to/geometry_scan_full
python repair_degenerate_grid.py --root /path/to/geometry_scan_full
```

Dependencies are listed in `requirements_geometry.txt`.
