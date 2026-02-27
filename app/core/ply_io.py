"""Read and write PLY point cloud files with semantic label support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


@dataclass
class PointCloud:
    """Container for a point cloud with optional labels."""

    xyz: np.ndarray          # (N, 3) float64 — world coordinates
    rgb: np.ndarray          # (N, 3) uint8   — per-point colour
    normals: np.ndarray | None = None  # (N, 3) float64 — optional normals
    labels: np.ndarray | None = None   # (N,)   int32   — semantic class ids
    confidences: np.ndarray | None = None  # (N,) float32 — label confidence


def read_ply(path: str | Path) -> PointCloud:
    """Load a PLY file into a PointCloud.

    Supports PLY files with at least (x, y, z) vertex properties.
    RGB is read from (red, green, blue) if present.
    Normals are read from (nx, ny, nz) if present.
    Labels/confidences are read if present (for round-tripping).
    """
    plydata = PlyData.read(str(path))
    vertex = plydata["vertex"]

    xyz = np.column_stack([
        vertex["x"].astype(np.float64),
        vertex["y"].astype(np.float64),
        vertex["z"].astype(np.float64),
    ])

    # RGB — try standard names, fall back to zeros
    names = {p.name for p in vertex.properties}
    if {"red", "green", "blue"} <= names:
        rgb = np.column_stack([
            vertex["red"].astype(np.uint8),
            vertex["green"].astype(np.uint8),
            vertex["blue"].astype(np.uint8),
        ])
    else:
        rgb = np.zeros((len(xyz), 3), dtype=np.uint8)

    # Normals
    normals = None
    if {"nx", "ny", "nz"} <= names:
        normals = np.column_stack([
            vertex["nx"].astype(np.float64),
            vertex["ny"].astype(np.float64),
            vertex["nz"].astype(np.float64),
        ])

    # Labels (from previously labelled files)
    labels = None
    if "label" in names:
        labels = vertex["label"].astype(np.int32)

    confidences = None
    if "confidence" in names:
        confidences = vertex["confidence"].astype(np.float32)

    return PointCloud(
        xyz=xyz,
        rgb=rgb,
        normals=normals,
        labels=labels,
        confidences=confidences,
    )


def write_ply(
    path: str | Path,
    cloud: PointCloud,
    *,
    include_labels: bool = True,
) -> None:
    """Write a PointCloud to a PLY file.

    When *include_labels* is True and the cloud has labels, the output
    includes ``label`` (int32) and ``confidence`` (float32) vertex properties.
    """
    n = len(cloud.xyz)

    # Build dtype
    fields: list[tuple[str, str]] = [
        ("x", "f8"), ("y", "f8"), ("z", "f8"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    if cloud.normals is not None:
        fields += [("nx", "f8"), ("ny", "f8"), ("nz", "f8")]
    if include_labels and cloud.labels is not None:
        fields += [("label", "i4")]
    if include_labels and cloud.confidences is not None:
        fields += [("confidence", "f4")]

    dtype = np.dtype(fields)
    data = np.empty(n, dtype=dtype)

    data["x"] = cloud.xyz[:, 0]
    data["y"] = cloud.xyz[:, 1]
    data["z"] = cloud.xyz[:, 2]
    data["red"] = cloud.rgb[:, 0]
    data["green"] = cloud.rgb[:, 1]
    data["blue"] = cloud.rgb[:, 2]

    if cloud.normals is not None:
        data["nx"] = cloud.normals[:, 0]
        data["ny"] = cloud.normals[:, 1]
        data["nz"] = cloud.normals[:, 2]

    if include_labels and cloud.labels is not None:
        data["label"] = cloud.labels
    if include_labels and cloud.confidences is not None:
        data["confidence"] = cloud.confidences

    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(path))


def write_colored_ply(
    path: str | Path,
    cloud: PointCloud,
    label_colors: list[tuple[int, int, int]],
) -> None:
    """Write a PLY where point colours are replaced by label colours.

    Useful for quick visual inspection — each semantic class gets a
    distinct colour.  Points with no label (or label -1) keep their
    original colour.
    """
    if cloud.labels is None:
        raise ValueError("PointCloud has no labels to colorise")

    # Vectorised colour assignment (replaces per-point Python loop).
    new_rgb = cloud.rgb.copy()
    palette = np.array(label_colors, dtype=np.uint8)  # (C, 3)

    valid_mask = (cloud.labels >= 0) & (cloud.labels < len(label_colors))
    valid_indices = np.nonzero(valid_mask)[0]
    new_rgb[valid_indices] = palette[cloud.labels[valid_indices]]

    colored = PointCloud(
        xyz=cloud.xyz,
        rgb=new_rgb,
        normals=cloud.normals,
        labels=cloud.labels,
        confidences=cloud.confidences,
    )

    write_ply(path, colored, include_labels=True)
