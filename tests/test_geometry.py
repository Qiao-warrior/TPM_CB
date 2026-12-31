from pathlib import Path
import numpy as np
from asteroid_tpm.mesh import load_shape_obj
from asteroid_tpm.bvh import build_bvh
from asteroid_tpm.visibility import build_face_visibility_graph

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = ROOT / "validation/inputs/anchor/contact_binary.obj"

def test_anchor_mesh_and_graph():
    shape = load_shape_obj(ANCHOR)
    assert shape.n_faces == 2408
    assert shape.n_vertices == 1206
    assert np.all(shape.face_areas > 0)
    bvh = build_bvh(shape.nodes[shape.faces])
    graph = build_face_visibility_graph(shape, bvh)
    assert graph.nnz == 42828
    # View factors are non-negative and no row exceeds unity.
    assert np.all(graph.data >= 0)
    assert np.max(np.asarray(graph.sum(axis=1)).ravel()) <= 1.0 + 1e-12
