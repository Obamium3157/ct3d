"""Laplacian smoothing of triangulated surfaces."""

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # No SciPy stubs.

from ct3d.core.config import MeshSmoothingConfig
from ct3d.meshing.surface import SurfaceMesh


def smooth_mesh(mesh: SurfaceMesh, settings: MeshSmoothingConfig) -> SurfaceMesh:
    """Return a separate mesh with vertices in LPS (x, y, z) mm.

    Each iteration moves vertices toward their edge neighbors. Triangle
    indices and winding are copied unchanged. Disabled smoothing, empty
    meshes, and isolated vertices retain their original coordinates.
    """
    vertices = mesh.vertices_lps_mm.copy()
    faces = mesh.faces.copy()
    if not settings.enabled or not faces.size:
        return SurfaceMesh(vertices, faces)

    # Add both directions for each edge, then give repeated edges unit weight.
    starts = faces.ravel()
    ends = faces[:, [1, 2, 0]].ravel()
    count = len(vertices)
    adjacency = csr_matrix(
        (
            np.ones(2 * starts.size),
            (np.concatenate((starts, ends)), np.concatenate((ends, starts))),
        ),
        shape=(count, count),
    )
    adjacency.data.fill(1)
    degree = np.diff(adjacency.indptr)[:, None]
    divisor = np.maximum(degree, 1)
    for _ in range(settings.iterations):
        displacement = (adjacency @ vertices - degree * vertices) / divisor
        vertices += settings.relaxation * displacement
    return SurfaceMesh(vertices, faces)
