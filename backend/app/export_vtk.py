"""VTK XML ImageData (.vti) 3D volume exporter compatible with ParaView.

Writes standard VTK XML ImageData with inline base64-encoded binary arrays (each
prefixed with a 4-byte little-endian uint32 byte-count header per the VTK XML spec)
and X-fastest ``(nz, ny, nx)`` C-contiguous memory ordering.
"""

from __future__ import annotations

import base64
import struct

import numpy as np


def _encode_vtk_binary_array(arr: np.ndarray) -> str:
    """Encode a 3D (nx, ny, nz) numpy array into VTK XML base64 binary payload (X-fastest)."""
    # VTK ImageData stores point (i, j, k) with i fastest -> C-contiguous (nz, ny, nx)
    vtk_order = np.ascontiguousarray(arr.transpose(2, 1, 0))
    raw = vtk_order.tobytes()
    header = struct.pack("<I", len(raw))
    return base64.b64encode(header + raw).decode("ascii")


def build_vtk_image_data_vti(
    nx: int,
    ny: int,
    nz: int,
    *,
    spacing: float = 1.0,
    fields: dict[str, np.ndarray],
    obstacle: np.ndarray | None = None,
) -> bytes:
    """Serialize 3D scalar fields and obstacle mask into a ParaView-ready ``.vti`` file."""
    sp = float(spacing) if spacing > 0 else 1.0
    extent = f"0 {nx - 1} 0 {ny - 1} 0 {nz - 1}"
    scalar_names = list(fields.keys())
    default_scalar = scalar_names[0] if scalar_names else "obstacle"

    lines: list[str] = [
        '<?xml version="1.0"?>',
        '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian" header_type="UInt32">',
        f'  <ImageData WholeExtent="{extent}" Origin="0 0 0" Spacing="{sp:.6g} {sp:.6g} {sp:.6g}">',
        f'    <Piece Extent="{extent}">',
        f'      <PointData Scalars="{default_scalar}">',
    ]

    for name, arr in fields.items():
        if arr.shape != (nx, ny, nz):
            raise ValueError(f"Field '{name}' shape {arr.shape} != ({nx}, {ny}, {nz})")
        f32 = np.asarray(arr, dtype="<f4")
        encoded = _encode_vtk_binary_array(f32)
        lines.append(
            f'        <DataArray type="Float32" Name="{name}" NumberOfComponents="1" format="binary">'
        )
        lines.append(f"          {encoded}")
        lines.append("        </DataArray>")

    if obstacle is not None:
        if obstacle.shape != (nx, ny, nz):
            raise ValueError(f"Obstacle shape {obstacle.shape} != ({nx}, {ny}, {nz})")
        u8 = np.asarray(obstacle, dtype=np.uint8)
        encoded = _encode_vtk_binary_array(u8)
        lines.append(
            '        <DataArray type="UInt8" Name="obstacle" NumberOfComponents="1" format="binary">'
        )
        lines.append(f"          {encoded}")
        lines.append("        </DataArray>")

    lines.extend(
        [
            "      </PointData>",
            "    </Piece>",
            "  </ImageData>",
            "</VTKFile>",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")
