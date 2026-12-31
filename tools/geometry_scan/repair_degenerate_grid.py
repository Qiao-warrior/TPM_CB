#!/usr/bin/env python3
"""Repair degenerate or non-watertight meshes produced by generate_full_grid.py.

The repair has two stages:

1. If a mesh is not watertight, close it with pymeshfix.
2. If any triangle has area <= ``1e-10 * bbox_diagonal^2`` (the threshold used
   by the final ShapeModel), remove the degenerate triangles by a small local
   vertex perturbation.  Perturbation is preferred over deleting faces because
   it preserves the closed triangle connectivity and avoids re-creating the same
   sliver when a hole is filled.

The repaired set is written to ``inputs_repaired/`` and a new manifest and
repair report are written next to the input manifest.  Original meshes are not
modified.

Dependencies: numpy, trimesh, pymeshfix.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import trimesh

try:
    import pymeshfix
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "pymeshfix is required to close non-watertight meshes; install it with "
        "`pip install pymeshfix`"
    ) from exc

REL_AREA_RTOL = 1e-10
TARGET_RATIO = 10.0 * REL_AREA_RTOL
REPAIR_TRIGGER = 5.0 * REL_AREA_RTOL
MAX_PERTURB_ITER = 300


def face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    return 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )


def bbox_diagonal(vertices: np.ndarray) -> float:
    return float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))


def min_area_ratio(vertices: np.ndarray, faces: np.ndarray) -> float:
    diag = bbox_diagonal(vertices)
    if diag <= 0.0 or faces.size == 0:
        return 0.0
    return float(face_areas(vertices, faces).min() / diag**2)


def _is_watertight(vertices: np.ndarray, faces: np.ndarray) -> bool:
    return bool(trimesh.Trimesh(vertices, faces, process=False).is_watertight)


def _close_mesh(vertices: np.ndarray, faces: np.ndarray):
    v, f = pymeshfix.clean_from_arrays(vertices, faces)
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    if not _is_watertight(v, f):
        raise RuntimeError("pymeshfix did not produce a watertight mesh")
    return v, f


def _perturb_degenerate_faces(vertices: np.ndarray, faces: np.ndarray):
    """Move one vertex of each sliver slightly to raise its area.

    The topology is never changed.  For the worst current sliver, the shortest
    edge is found and one of its endpoints is moved away from the opposite long
    edge until the target area is reached.  The loop continues until every
    triangle is above the target ratio.
    """
    v = np.array(vertices, dtype=np.float64, copy=True)
    f = np.array(faces, dtype=np.int64, copy=True)
    for iteration in range(MAX_PERTURB_ITER):
        areas = face_areas(v, f)
        diag = bbox_diagonal(v)
        threshold = REPAIR_TRIGGER * diag**2
        degenerate = np.flatnonzero(areas <= threshold)
        if degenerate.size == 0:
            return v, f, iteration

        i = int(degenerate[np.argmin(areas[degenerate])])
        tri = f[i]
        edges = [
            (tri[0], tri[1], tri[2]),
            (tri[1], tri[2], tri[0]),
            (tri[2], tri[0], tri[1]),
        ]
        u, other, w = min(
            edges, key=lambda e: np.linalg.norm(v[e[0]] - v[e[1]])
        )
        # Move the lower-valence endpoint of the shortest edge.
        degree = np.bincount(f.ravel(), minlength=v.shape[0])
        move = u if degree[u] <= degree[other] else other
        anchor = other if move == u else u

        normal = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
        normal_norm = np.linalg.norm(normal)
        if normal_norm == 0.0:
            raise RuntimeError("encountered a zero-area triangle with no normal")
        normal /= normal_norm

        long_edge = v[w] - v[anchor]
        length = np.linalg.norm(long_edge)
        if length == 0.0:
            raise RuntimeError("encountered a zero-length long edge")
        along = long_edge / length
        in_plane = np.cross(normal, along)
        in_plane_norm = np.linalg.norm(in_plane)
        if in_plane_norm == 0.0:
            raise RuntimeError("failed to construct an in-plane perturbation")
        in_plane /= in_plane_norm

        target_area = TARGET_RATIO * diag**2
        target_height = 2.0 * target_area / length
        current_height = (
            np.linalg.norm(np.cross(v[move] - v[anchor], long_edge)) / length
        )
        direction = 1.0 if np.dot(v[move] - v[anchor], in_plane) >= 0.0 else -1.0
        if current_height < 1e-16:
            direction = 1.0
        shift = target_height - current_height
        v[move] += direction * shift * in_plane
    raise RuntimeError("maximum perturbation iterations exceeded")


def repair_mesh(vertices: np.ndarray, faces: np.ndarray):
    """Repair one mesh and return vertices, faces and a report dictionary."""
    v0 = np.asarray(vertices, dtype=np.float64)
    f0 = np.asarray(faces, dtype=np.int64)
    wt_before = _is_watertight(v0, f0)
    deg_before = int(np.sum(face_areas(v0, f0) <= REL_AREA_RTOL * bbox_diagonal(v0) ** 2))
    ratio_before = min_area_ratio(v0, f0)
    volume_before = abs(float(trimesh.Trimesh(v0, f0, process=False).volume))

    v, f = v0, f0
    used_pymeshfix = False
    if not wt_before:
        v, f = _close_mesh(v, f)
        used_pymeshfix = True

    v, f, iterations = _perturb_degenerate_faces(v, f)
    wt_after = _is_watertight(v, f)
    ratio_after = min_area_ratio(v, f)
    volume_after = abs(float(trimesh.Trimesh(v, f, process=False).volume))
    if not wt_after:
        raise RuntimeError("repaired mesh is not watertight")
    if ratio_after <= REL_AREA_RTOL:
        raise RuntimeError(f"repaired mesh still has a degenerate face: {ratio_after:.3e}")

    report = dict(
        watertight_before=wt_before,
        watertight_after=wt_after,
        degenerate_faces_before=deg_before,
        degenerate_faces_after=int(np.sum(face_areas(v, f) <= REL_AREA_RTOL * bbox_diagonal(v) ** 2)),
        n_faces_before=int(f0.shape[0]),
        n_faces_after=int(f.shape[0]),
        min_area_ratio_before=ratio_before,
        min_area_ratio_after=ratio_after,
        pymeshfix_used=used_pymeshfix,
        perturbation_iterations=int(iterations),
        volume_change=abs(volume_after - volume_before),
    )
    return v, f, report


def read_manifest(path: Path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.cwd()))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--output-manifest", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    manifest_path = Path(args.manifest) if args.manifest else root / "model_manifest.csv"
    out_root = Path(args.output_root) if args.output_root else root / "inputs_repaired"
    out_manifest = Path(args.output_manifest) if args.output_manifest else root / "model_manifest_repaired.csv"
    report_path = Path(args.report) if args.report else root / "repair_report.csv"
    rows = read_manifest(manifest_path)
    out_root.mkdir(parents=True, exist_ok=True)

    new_rows = []
    report_rows = []
    for k, row in enumerate(rows, 1):
        model_id = row["model_id"]
        src_dir = out_root / model_id
        src_dir.mkdir(parents=True, exist_ok=True)
        src_obj = root / "inputs" / model_id / "contact_binary.obj"
        src_neck = root / "inputs" / model_id / "neck_faces.csv"
        src_meta = root / "inputs" / model_id / "metadata.json"
        mesh = trimesh.load(src_obj, process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        needs_repair = (not mesh.is_watertight) or (
            min_area_ratio(vertices, faces) <= REPAIR_TRIGGER
        )

        if needs_repair:
            v_new, f_new, rep = repair_mesh(vertices, faces)
        else:
            v_new, f_new = vertices, faces
            rep = dict(
                watertight_before=True, watertight_after=True,
                degenerate_faces_before=0, degenerate_faces_after=0,
                n_faces_before=int(faces.shape[0]), n_faces_after=int(faces.shape[0]),
                min_area_ratio_before=min_area_ratio(vertices, faces),
                min_area_ratio_after=min_area_ratio(vertices, faces),
                pymeshfix_used=False, perturbation_iterations=0, volume_change=0.0,
            )

        repaired_mesh = trimesh.Trimesh(v_new, f_new, process=False)
        repaired_mesh.fix_normals()
        repaired_mesh.export(src_dir / "contact_binary.obj")

        meta = json.loads(Path(src_meta).read_text())
        meta["obj"] = str(src_dir / "contact_binary.obj")
        meta["neck"] = str(src_dir / "neck_faces.csv")
        meta["outdir"] = str(root / "runs_repaired" / model_id)
        meta["n_face"] = int(repaired_mesh.faces.shape[0])
        # Rebuild the neck mask with the original analytic neck geometry.
        centers = repaired_mesh.triangles_center
        rr = np.hypot(centers[:, 1], centers[:, 2])
        mask = (
            (np.abs(centers[:, 0] - float(meta["neck_x"])) <= float(meta["neck_half_width"]))
            & (rr <= 2.0 * float(meta["neck_radius"]))
        )
        meta["n_neck"] = int(mask.sum())
        if meta["n_neck"] < 20:
            raise RuntimeError(f"{model_id}: repaired neck has too few faces")
        (src_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
        ids = np.flatnonzero(mask) + 1
        (src_dir / "neck_faces.csv").write_text(
            "FaceID\n" + "\n".join(str(int(i)) for i in ids) + "\n"
        )

        new_row = dict(row)
        new_row["obj"] = str(src_dir / "contact_binary.obj")
        new_row["neck"] = str(src_dir / "neck_faces.csv")
        new_row["outdir"] = meta["outdir"]
        new_row["n_face"] = meta["n_face"]
        new_row["n_neck"] = meta["n_neck"]
        new_rows.append(new_row)
        report_rows.append(dict(
            model_id=model_id, changed=bool(needs_repair),
            **rep,
            n_neck_after=meta["n_neck"],
        ))
        print(
            f"[{k}/{len(rows)}] {model_id} changed={needs_repair} "
            f"wt={rep['watertight_after']} ratio={rep['min_area_ratio_after']:.3e}",
            flush=True,
        )

    if new_rows:
        with open(out_manifest, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(new_rows[0].keys()))
            w.writeheader()
            w.writerows(new_rows)
    if report_rows:
        with open(report_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(report_rows[0].keys()))
            w.writeheader()
            w.writerows(report_rows)
    print(f"repaired {sum(1 for r in report_rows if r['changed'])}/{len(report_rows)} models")
    print("wrote", out_root)
    print("wrote", out_manifest)
    print("wrote", report_path)


if __name__ == "__main__":
    main()
