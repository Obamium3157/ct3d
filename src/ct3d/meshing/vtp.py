"""VTK PolyData export for triangulated surfaces."""

from pathlib import Path

import numpy as np

from ct3d.meshing.surface import SurfaceMesh


def write_vtp(mesh: SurfaceMesh, path: Path) -> None:
    """Write a standalone VTP with triangles and vertices in LPS (x, y, z) mm.

    The SPACE field lets readers such as 3D Slicer identify the coordinate system.
    Raises FileExistsError if the destination already exists. Other I/O errors
    propagate.
    """
    points = mesh.vertices_lps_mm
    faces = mesh.faces
    offsets = np.arange(3, 3 * len(faces) + 1, 3, dtype=np.int64)
    with path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(
            '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n'
            "<PolyData>\n"
            "<FieldData>\n"
            '<Array type="String" Name="SPACE" NumberOfTuples="1" format="ascii">\n'
            # VTK ASCII string arrays use null-terminated character codes.
            "76 80 83 0\n"
            "</Array>\n</FieldData>\n"
            f'<Piece NumberOfPoints="{len(points)}" NumberOfPolys="{len(faces)}" '
            'NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0">\n'
            '<Points><DataArray type="Float64" NumberOfComponents="3" '
            'format="ascii">\n'
        )
        np.savetxt(stream, points, fmt="%.17g")
        stream.write(
            "</DataArray></Points>\n"
            '<Polys><DataArray type="Int32" Name="connectivity" format="ascii">\n'
        )
        np.savetxt(stream, faces, fmt="%d")
        stream.write(
            '</DataArray>\n<DataArray type="Int64" Name="offsets" format="ascii">\n'
        )
        np.savetxt(stream, offsets, fmt="%d")
        stream.write("</DataArray></Polys>\n</Piece></PolyData></VTKFile>\n")
