"""Binary WebSocket frame encoding and protocol definitions for AeroLab."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Final

import numpy as np

# Little-endian "AERO" magic bytes (0x4F524541)
FRAME_MAGIC: Final[int] = 0x4F524541
PROTOCOL_VERSION: Final[int] = 1

FRAME_TYPE_FIELD_U8: Final[int] = 1
FRAME_TYPE_FIELD_F32: Final[int] = 2
FRAME_TYPE_OBSTACLE_U8: Final[int] = 3
FRAME_TYPE_PARTICLES_F32: Final[int] = 4
FRAME_TYPE_SURFACE_U8: Final[int] = 5

# Header layout (40 bytes, little-endian, 4-byte aligned):
#   magic       uint32  (4)
#   version     uint16  (2)
#   frame_type  uint16  (2)
#   width       uint32  (4)
#   height      uint32  (4)
#   step        uint32  (4)
#   field_id    uint32  (4)
#   min_val     float32 (4)
#   max_val     float32 (4)
#   compute_ms  float32 (4)
#   seq         uint32  (4)
HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<IHHIIIIfffI")
HEADER_SIZE: Final[int] = HEADER_STRUCT.size  # 40 bytes

FIELD_IDS: Final[dict[str, int]] = {
    "speed": 0,
    "vorticity": 1,
    "pressure": 2,
    "smoke": 3,
    "streamlines": 4,
    "q_criterion": 5,
}

FIELD_ID_TO_NAME: Final[dict[int, str]] = {v: k for k, v in FIELD_IDS.items()}


@dataclass(frozen=True)
class DecodedFrame:
    """Decoded binary frame for testing and tooling."""

    version: int
    frame_type: int
    width: int
    height: int
    step: int
    field_id: int
    min_val: float
    max_val: float
    compute_ms: float
    seq: int
    payload: np.ndarray


def encode_field_u8(
    data: np.ndarray,
    *,
    step: int,
    field_id: int,
    min_val: float,
    max_val: float,
    compute_ms: float,
    seq: int,
) -> bytes:
    """Pack a 2D row-major uint8 scalar field into a binary WebSocket frame."""
    if data.ndim != 2 or data.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 array, got shape={data.shape}, dtype={data.dtype}")
    contiguous = np.ascontiguousarray(data)
    height, width = contiguous.shape
    header = HEADER_STRUCT.pack(
        FRAME_MAGIC,
        PROTOCOL_VERSION,
        FRAME_TYPE_FIELD_U8,
        width,
        height,
        step,
        field_id,
        float(min_val),
        float(max_val),
        float(compute_ms),
        seq,
    )
    return header + contiguous.tobytes()


def encode_field_f32(
    data: np.ndarray,
    *,
    step: int,
    field_id: int,
    min_val: float,
    max_val: float,
    compute_ms: float,
    seq: int,
) -> bytes:
    """Pack a 2D row-major float32 scalar field into a binary WebSocket frame."""
    if data.ndim != 2 or data.dtype != np.float32:
        raise ValueError(f"Expected 2D float32 array, got shape={data.shape}, dtype={data.dtype}")
    contiguous = np.ascontiguousarray(data, dtype="<f4")
    height, width = contiguous.shape
    header = HEADER_STRUCT.pack(
        FRAME_MAGIC,
        PROTOCOL_VERSION,
        FRAME_TYPE_FIELD_F32,
        width,
        height,
        step,
        field_id,
        float(min_val),
        float(max_val),
        float(compute_ms),
        seq,
    )
    return header + contiguous.tobytes()


def encode_obstacle_u8(
    mask: np.ndarray,
    *,
    step: int,
    seq: int,
) -> bytes:
    """Pack a 2D row-major uint8 obstacle mask (0=fluid, 1=solid)."""
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 mask, got shape={mask.shape}, dtype={mask.dtype}")
    contiguous = np.ascontiguousarray(mask)
    height, width = contiguous.shape
    header = HEADER_STRUCT.pack(
        FRAME_MAGIC,
        PROTOCOL_VERSION,
        FRAME_TYPE_OBSTACLE_U8,
        width,
        height,
        step,
        0,
        0.0,
        1.0,
        0.0,
        seq,
    )
    return header + contiguous.tobytes()


def encode_particles_f32(
    particles: np.ndarray,
    *,
    step: int,
    compute_ms: float,
    seq: int,
) -> bytes:
    """Pack an (N, 4) float32 3D tracer particle array (x, y, z, speed) into a binary frame."""
    if particles.ndim != 2 or particles.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) float32 particle array, got shape={particles.shape}")
    contiguous = np.ascontiguousarray(particles, dtype="<f4")
    count = contiguous.shape[0]
    header = HEADER_STRUCT.pack(
        FRAME_MAGIC,
        PROTOCOL_VERSION,
        FRAME_TYPE_PARTICLES_F32,
        count,
        4,
        step,
        0,
        0.0,
        1.0,
        float(compute_ms),
        seq,
    )
    return header + contiguous.tobytes()


def encode_surface_u8(
    data: np.ndarray,
    *,
    step: int,
    mode_id: int,
    min_val: float,
    max_val: float,
    compute_ms: float,
    seq: int,
) -> bytes:
    """Pack a 1D uint8 per-vertex surface scalar array (Cp or speed) for smooth 3D CAD meshes."""
    if data.ndim != 1 or data.dtype != np.uint8:
        raise ValueError(f"Expected 1D uint8 array, got shape={data.shape}, dtype={data.dtype}")
    contiguous = np.ascontiguousarray(data)
    n_verts = int(contiguous.shape[0])
    header = HEADER_STRUCT.pack(
        FRAME_MAGIC,
        PROTOCOL_VERSION,
        FRAME_TYPE_SURFACE_U8,
        n_verts,
        1,
        step,
        mode_id,
        float(min_val),
        float(max_val),
        float(compute_ms),
        seq,
    )
    return header + contiguous.tobytes()


def decode_frame(raw: bytes) -> DecodedFrame:
    """Decode a binary AeroLab frame into metadata and a 2D numpy array."""
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Frame too short: {len(raw)} < {HEADER_SIZE}")
    (
        magic,
        version,
        frame_type,
        width,
        height,
        step,
        field_id,
        min_val,
        max_val,
        compute_ms,
        seq,
    ) = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != FRAME_MAGIC:
        raise ValueError(f"Invalid frame magic: 0x{magic:08X}")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"Unsupported protocol version: {version}")

    body = raw[HEADER_SIZE:]
    if frame_type in (FRAME_TYPE_FIELD_U8, FRAME_TYPE_OBSTACLE_U8):
        expected = width * height
        if len(body) != expected:
            raise ValueError(f"Payload size mismatch: {len(body)} != {expected}")
        payload = np.frombuffer(body, dtype=np.uint8).reshape((height, width))
    elif frame_type == FRAME_TYPE_FIELD_F32:
        expected = width * height * 4
        if len(body) != expected:
            raise ValueError(f"Payload size mismatch: {len(body)} != {expected}")
        payload = np.frombuffer(body, dtype="<f4").reshape((height, width))
    elif frame_type == FRAME_TYPE_PARTICLES_F32:
        expected = width * height * 4
        if len(body) != expected:
            raise ValueError(f"Payload size mismatch: {len(body)} != {expected}")
        payload = np.frombuffer(body, dtype="<f4").reshape((width, height))
    elif frame_type == FRAME_TYPE_SURFACE_U8:
        expected = width
        if len(body) != expected:
            raise ValueError(f"Payload size mismatch: {len(body)} != {expected}")
        payload = np.frombuffer(body, dtype=np.uint8)
    else:
        raise ValueError(f"Unknown frame type: {frame_type}")

    return DecodedFrame(
        version=version,
        frame_type=frame_type,
        width=width,
        height=height,
        step=step,
        field_id=field_id,
        min_val=min_val,
        max_val=max_val,
        compute_ms=compute_ms,
        seq=seq,
        payload=payload,
    )
