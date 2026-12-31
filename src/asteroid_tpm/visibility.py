"""Face-to-face visibility graph, view factors, and solar shadow masks."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from .bvh import BVH, any_hit, illumination_mask
from .mesh import Shape


@dataclass
class Visibility:
    graph: csr_matrix          # F[i, j] = view factor from i to j
    sun_masks: np.ndarray      # (n_phase, n_face) bool, True = illuminated
    offset: float
    scene_scale: float


def _segment_tolerance(shape: Shape, length: float) -> float:
    if length <= 0.0:
        return 1.0
    eps = max(1e-12, 128.0 * np.finfo(np.float64).eps * shape.scene_scale / length)
    return min(eps, 1e-4)


def build_face_visibility_graph(shape: Shape, bvh: BVH):
    """Return a CSR matrix of centre-point view factors for mutually visible faces.

    Candidate pairs satisfy the direct-exchange condition
    ``(c_j-c_i)·n_i > 0`` and ``(c_j-c_i)·n_j < 0``.  A segment between the
    centres is tested against the whole mesh for occlusion, excluding only the
    source and target triangles.  Both directions are stored with the
    corresponding centre-point view factor.
    """
    n = shape.n_faces
    centers = shape.face_centers
    normals = shape.face_normals
    areas = shape.face_areas
    tris = bvh.triangles
    rows, cols, vals = [], [], []
    offset = max(1e-9 * shape.scene_scale, 128.0 * np.finfo(np.float64).eps * shape.scene_scale)
    for i in range(n):
        ci = centers[i]
        ni = normals[i]
        for j in range(i + 1, n):
            R = centers[j] - ci
            if np.dot(R, ni) <= 0.0 or np.dot(R, normals[j]) >= 0.0:
                continue
            L = float(np.linalg.norm(R))
            if L == 0.0:
                continue
            d = R / L
            eps_t = _segment_tolerance(shape, L)
            blocked = any_hit(
                ci, d, eps_t * L, (1.0 - eps_t) * L, i, j,
                tris, bvh.order, bvh.bbox_min, bvh.bbox_max,
                bvh.left, bvh.right, bvh.start, bvh.count,
            )
            if blocked:
                continue
            cos_i = max(0.0, float(np.dot(ni, d)))
            cos_j = max(0.0, float(-np.dot(normals[j], d)))
            fij = cos_i * cos_j * areas[j] / (np.pi * L * L)
            fji = cos_i * cos_j * areas[i] / (np.pi * L * L)
            rows.extend((i, j))
            cols.extend((j, i))
            vals.extend((fij, fji))
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    return csr_matrix((vals, (rows, cols)), shape=(n, n))


def compute_sun_masks(shape: Shape, bvh: BVH, sun_directions_one_cycle: np.ndarray) -> np.ndarray:
    """Compute the self-shadow mask for one rotation cycle of sun directions."""
    offset = max(1e-9 * shape.scene_scale, 128.0 * np.finfo(np.float64).eps * shape.scene_scale)
    return illumination_mask(
        np.asarray(sun_directions_one_cycle, dtype=np.float64),
        shape.face_centers, shape.face_normals, offset,
        bvh.triangles, bvh.order, bvh.bbox_min, bvh.bbox_max,
        bvh.left, bvh.right, bvh.start, bvh.count,
    )


def prepare_visibility(
    shape: Shape,
    bvh: BVH,
    sun_directions_one_cycle: np.ndarray,
    *,
    with_self_shadowing: bool = True,
) -> Visibility:
    """Build the view-factor graph and one rotation-cycle of shadow masks."""
    graph = build_face_visibility_graph(shape, bvh)
    offset = max(1e-9 * shape.scene_scale, 128.0 * np.finfo(np.float64).eps * shape.scene_scale)
    if with_self_shadowing:
        masks = illumination_mask(
            np.asarray(sun_directions_one_cycle, dtype=np.float64),
            shape.face_centers, shape.face_normals, offset,
            bvh.triangles, bvh.order, bvh.bbox_min, bvh.bbox_max,
            bvh.left, bvh.right, bvh.start, bvh.count,
        )
    else:
        masks = np.ones((sun_directions_one_cycle.shape[0], shape.n_faces), dtype=np.bool_)
    return Visibility(graph, masks, offset, shape.scene_scale)
