"""Topology-preserving edge contraction for closed triangulated surfaces."""

import numpy as np
from numpy.typing import NDArray

from ct3d.core.config import MeshDecimationConfig
from ct3d.meshing.surface import SurfaceMesh


class MeshDecimationError(ValueError):
    """The triangle cap could not be met within the decimation constraints."""


def _contraction_faces(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int32],
    incident: list[set[int]],
    keep: int,
    remove: int,
    midpoint: NDArray[np.float64],
) -> tuple[list[int], NDArray[np.int32]] | None:
    shared = incident[keep] & incident[remove]
    keep_link = set(faces[sorted(incident[keep])].ravel()) - {keep, remove}
    remove_link = set(faces[sorted(incident[remove])].ravel()) - {keep, remove}
    if len(shared) != 2 or keep_link & remove_link != (
        set(faces[sorted(shared)].ravel()) - {keep, remove}
    ):
        return None

    surviving = sorted(incident[keep] ^ incident[remove])
    before = faces[surviving]
    after = np.where(before == remove, keep, before).astype(np.int32)
    # The vertex link test alone allows the last collapse of a tetrahedron.
    if len({tuple(sorted(face)) for face in after}) != len(after):
        return None

    old_triangles = vertices[before]
    new_triangles = vertices[after]
    new_triangles[after == keep] = midpoint
    old_normals = np.cross(
        old_triangles[:, 1] - old_triangles[:, 0],
        old_triangles[:, 2] - old_triangles[:, 0],
    )
    new_normals = np.cross(
        new_triangles[:, 1] - new_triangles[:, 0],
        new_triangles[:, 2] - new_triangles[:, 0],
    )
    if np.any(np.einsum("ij,ij->i", old_normals, new_normals) <= 0):
        return None
    return surviving, after


def decimate_mesh(mesh: SurfaceMesh, settings: MeshDecimationConfig) -> SurfaceMesh:
    """Reduce a closed, consistently wound manifold mesh in LPS (x, y, z) mm.

    The input is never modified. The cap is an upper bound. Raises
    MeshDecimationError if greedy contractions cannot meet the cap while
    preserving topology and the configured surface deviation bound in mm.
    """
    limit = settings.max_triangles
    count = len(mesh.faces)
    if limit is None or count <= limit:
        return mesh

    vertices = mesh.vertices_lps_mm.copy()
    faces = mesh.faces.copy()
    active = np.ones(count, dtype=bool)
    radius = np.zeros(len(vertices))
    incident: list[set[int]] = [set() for _ in vertices]
    for face_id, face in enumerate(faces):
        for vertex in face.tolist():
            incident[vertex].add(face_id)

    while count > limit:
        # A consistently wound closed surface lists each edge once in each
        # direction. Process shortest edges first, with stable ties.
        edges = faces[active][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        edges = edges[edges[:, 0] < edges[:, 1]]
        lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
        touched = np.zeros(len(vertices), dtype=bool)
        previous_count = count
        for edge_id in np.argsort(lengths, kind="stable"):
            keep, remove = map(int, edges[edge_id])
            if touched[keep] or touched[remove]:
                continue
            midpoint = vertices[keep] + (vertices[remove] - vertices[keep]) * 0.5
            # Bound how far each original vertex represented here has moved.
            # Composing the contractions maps original triangles onto the
            # surviving triangles, edges and vertices. Barycentric interpolation
            # extends the vertex bound to every point in both directions.
            displacement = np.linalg.norm(vertices[[keep, remove]] - midpoint, axis=1)
            new_radius = (radius[[keep, remove]] + displacement).max()
            if new_radius > settings.max_surface_error_mm:
                continue
            contraction = _contraction_faces(
                vertices, faces, incident, keep, remove, midpoint
            )
            if contraction is None:
                continue

            surviving, after = contraction
            removed = sorted(incident[keep] & incident[remove])
            for face_id in surviving + removed:
                for vertex in faces[face_id].tolist():
                    incident[vertex].remove(face_id)
                    touched[vertex] = True
            faces[surviving] = after
            for face_id, face in zip(surviving, after.tolist(), strict=True):
                for vertex in face:
                    incident[vertex].add(face_id)
            active[removed] = False
            vertices[keep] = midpoint
            radius[keep] = new_radius
            count -= len(removed)
            if count <= limit:
                break

        if count == previous_count:
            raise MeshDecimationError(
                f"stopped at {count} triangles (target {limit}) within the "
                f"{settings.max_surface_error_mm:g} mm surface deviation budget "
                "and topology constraints"
            )

    used, remapped = np.unique(faces[active].ravel(), return_inverse=True)
    return SurfaceMesh(vertices[used], remapped.reshape(-1, 3).astype(np.int32))
