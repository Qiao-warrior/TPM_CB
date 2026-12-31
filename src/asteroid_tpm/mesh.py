"""Triangle mesh loading and per-face geometry.

The OBJ parser stores vertex coordinates in single precision before converting
them to double precision and applying the requested scale.  This keeps the
precision convention of the reference mesh data while retaining double
precision in all subsequent numerical operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Shape:
    nodes: np.ndarray              # (n_vertex, 3)
    faces: np.ndarray              # (n_face, 3), zero-based
    face_centers: np.ndarray       # (n_face, 3)
    face_normals: np.ndarray       # (n_face, 3), unit
    face_areas: np.ndarray         # (n_face,)
    scene_scale: float

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def n_vertices(self) -> int:
        return int(self.nodes.shape[0])


def _read_obj(path, scale: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    vertices = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                ids = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
                for k in range(1, len(ids) - 1):
                    faces.append([ids[0], ids[k], ids[k + 1]])
    if not vertices or not faces:
        raise ValueError(f"OBJ file has no vertices/faces: {path}")
    # Keep the single-precision vertex convention of the reference mesh data.
    v = np.asarray(vertices, dtype=np.float32).astype(np.float64) * float(scale)
    f = np.asarray(faces, dtype=np.int64)
    return v, f


def shape_from_arrays(nodes: np.ndarray, faces: np.ndarray) -> Shape:
    nodes = np.asarray(nodes, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = nodes[faces]
    centers = tri.mean(axis=1)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    if np.any(twice_area <= 0.0):
        raise ValueError("mesh contains a degenerate triangle")
    normals = cross / twice_area[:, None]
    areas = 0.5 * twice_area
    scene_scale = float(np.max(np.linalg.norm(nodes, axis=1)))
    return Shape(nodes, faces, centers, normals, areas, scene_scale)


def load_shape_obj(path, scale: float = 1000.0) -> Shape:
    nodes, faces = _read_obj(Path(path), scale=scale)
    return shape_from_arrays(nodes, faces)


def load_neck_faces(path) -> np.ndarray:
    """Read a one-column CSV with a header and return zero-based face ids."""
    ids = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        first = True
        for line in fh:
            if first:
                first = False
                continue
            text = line.strip()
            if text:
                ids.append(int(float(text.split(",")[0])) - 1)
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        raise ValueError(f"no neck faces found: {path}")
    return ids
