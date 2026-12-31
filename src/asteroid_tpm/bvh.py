"""A small axis-aligned BVH for triangle ray/segment queries.

The tree is built once in Python and traversed in compiled NumPy loops with
Numba.  It is used for three construction-time operations:
  * face-to-face visibility graph construction,
  * direct-solar self-shadowing over a rotation cycle,
  * self-shadowing in the TPM time loop (via precomputed masks).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit


@dataclass
class BVH:
    triangles: np.ndarray      # (n, 3, 3)
    order: np.ndarray          # triangle ids
    bbox_min: np.ndarray       # (n_nodes, 3)
    bbox_max: np.ndarray
    left: np.ndarray           # child index; -1 for leaf
    right: np.ndarray
    start: np.ndarray          # leaf start in order
    count: np.ndarray          # 0 for internal node, >0 for leaf


def build_bvh(triangles: np.ndarray, leaf_size: int = 8) -> BVH:
    triangles = np.asarray(triangles, dtype=np.float64)
    n = triangles.shape[0]
    if n == 0:
        raise ValueError("cannot build a BVH for an empty mesh")
    tri_min = triangles.min(axis=1)
    tri_max = triangles.max(axis=1)
    centroids = 0.5 * (tri_min + tri_max)
    order = np.arange(n, dtype=np.int64)
    bbox_min = []
    bbox_max = []
    left = []
    right = []
    start = []
    count = []

    def new_node(lo, hi, is_leaf, left_child=-1, right_child=-1):
        idx = len(bbox_min)
        bbox_min.append(tri_min[order[lo:hi]].min(axis=0))
        bbox_max.append(tri_max[order[lo:hi]].max(axis=0))
        left.append(left_child)
        right.append(right_child)
        start.append(lo if is_leaf else 0)
        count.append(hi - lo if is_leaf else 0)
        return idx

    def build(lo, hi):
        # Create the node first, then fill its children.  The placeholder
        # child indices are replaced after recursive construction.
        idx = new_node(lo, hi, False)
        if hi - lo <= leaf_size:
            left[idx] = -1
            right[idx] = -1
            start[idx] = lo
            count[idx] = hi - lo
            return idx
        c = centroids[order[lo:hi]]
        axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
        perm = np.argsort(c[:, axis], kind="stable")
        order[lo:hi] = order[lo:hi][perm]
        mid = lo + (hi - lo) // 2
        if mid <= lo or mid >= hi:
            left[idx] = -1
            right[idx] = -1
            start[idx] = lo
            count[idx] = hi - lo
            return idx
        lch = build(lo, mid)
        rch = build(mid, hi)
        left[idx] = lch
        right[idx] = rch
        return idx

    build(0, n)
    return BVH(
        triangles,
        order,
        np.asarray(bbox_min, dtype=np.float64),
        np.asarray(bbox_max, dtype=np.float64),
        np.asarray(left, dtype=np.int64),
        np.asarray(right, dtype=np.int64),
        np.asarray(start, dtype=np.int64),
        np.asarray(count, dtype=np.int64),
    )


@njit(cache=True)
def _ray_aabb(origin, direction, tmin, tmax, bmin, bmax):
    t0 = tmin
    t1 = tmax
    for axis in range(3):
        d = direction[axis]
        if abs(d) < 1e-30:
            if origin[axis] < bmin[axis] or origin[axis] > bmax[axis]:
                return False, t0, t1
        else:
            inv = 1.0 / d
            a = (bmin[axis] - origin[axis]) * inv
            b = (bmax[axis] - origin[axis]) * inv
            if a > b:
                a, b = b, a
            if a > t0:
                t0 = a
            if b < t1:
                t1 = b
            if t0 > t1:
                return False, t0, t1
    return True, t0, t1


@njit(cache=True)
def _ray_triangle(origin, direction, v0, v1, v2, tmin, tmax):
    e1 = v1 - v0
    e2 = v2 - v0
    p = np.cross(direction, e2)
    det = np.dot(e1, p)
    if abs(det) < 1e-14:
        return False
    inv = 1.0 / det
    tvec = origin - v0
    u = np.dot(tvec, p) * inv
    if u < 0.0 or u > 1.0:
        return False
    q = np.cross(tvec, e1)
    v = np.dot(direction, q) * inv
    if v < 0.0 or u + v > 1.0:
        return False
    t = np.dot(e2, q) * inv
    return t > tmin and t < tmax


@njit(cache=True)
def any_hit(
    origin, direction, tmin, tmax,
    exclude_a, exclude_b,
    triangles, order,
    bbox_min, bbox_max, left, right, start, count,
):
    """Return True if a triangle (other than excluded ids) is hit."""
    stack = np.empty(128, dtype=np.int64)
    top = 0
    stack[top] = 0
    top += 1
    while top > 0:
        top -= 1
        node = stack[top]
        hit, _, _ = _ray_aabb(origin, direction, tmin, tmax, bbox_min[node], bbox_max[node])
        if not hit:
            continue
        if count[node] > 0:
            s = start[node]
            e = s + count[node]
            for pos in range(s, e):
                k = order[pos]
                if k == exclude_a or k == exclude_b:
                    continue
                tri = triangles[k]
                if _ray_triangle(origin, direction, tri[0], tri[1], tri[2], tmin, tmax):
                    return True
        else:
            l = left[node]
            r = right[node]
            if top + 2 >= stack.size:
                new_stack = np.empty(stack.size * 2, dtype=np.int64)
                new_stack[:stack.size] = stack
                stack = new_stack
            stack[top] = l
            stack[top + 1] = r
            top += 2
    return False


@njit(cache=True)
def illumination_mask(
    sun_directions, face_centers, face_normals,
    offset,
    triangles, order,
    bbox_min, bbox_max, left, right, start, count,
):
    """Compute (n_time, n_face) illuminated masks for the supplied sun directions."""
    n_time = sun_directions.shape[0]
    n_face = face_centers.shape[0]
    masks = np.zeros((n_time, n_face), dtype=np.bool_)
    for it in range(n_time):
        s = sun_directions[it]
        for i in range(n_face):
            if np.dot(face_normals[i], s) <= 0.0:
                continue
            origin = face_centers[i] + offset * s
            blocked = any_hit(
                origin, s, offset, np.inf, i, -1,
                triangles, order, bbox_min, bbox_max, left, right, start, count,
            )
            masks[it, i] = not blocked
    return masks
