"""Preprocessing for PTv3 inference — replicates Pointcept's test-time transforms.

Implements the exact preprocessing pipeline used by Pointcept for ScanNet200
evaluation: color normalization, coordinate centering, and voxel grid sampling.

These transforms must match Pointcept exactly or predictions will be wrong:
    1. NormalizeColor: uint8 [0, 255] -> float [0, 1]
    2. CenterShift: subtract coordinate mean (applied per-axis)
    3. GridSample: voxelize to regular grid, keeping one point per voxel

All operations are pure numpy/torch-cpu — no CUDA required for preprocessing.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _normalize_color(rgb: np.ndarray) -> np.ndarray:
    """Normalize uint8 RGB [0, 255] to float32 [0, 1].

    Matches Pointcept's NormalizeColor transform.

    Parameters
    ----------
    rgb : np.ndarray, shape (N, 3), dtype uint8
        Per-point RGB colors.

    Returns
    -------
    np.ndarray, shape (N, 3), dtype float32
        Normalized colors in [0, 1].
    """
    return rgb.astype(np.float32) / 255.0


def _center_shift(coord: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center coordinates by subtracting the mean.

    Matches Pointcept's CenterShift(apply_z=True) transform.

    Parameters
    ----------
    coord : np.ndarray, shape (N, 3)
        Point coordinates.

    Returns
    -------
    centered : np.ndarray, shape (N, 3)
        Centered coordinates.
    shift : np.ndarray, shape (3,)
        The subtracted mean (for potential inverse transform).
    """
    shift = coord.mean(axis=0)
    return (coord - shift).astype(np.float32), shift.astype(np.float32)


def _fnv_hash(coord_int: np.ndarray) -> np.ndarray:
    """FNV-1a hash for integer coordinates — used for voxel deduplication.

    Matches Pointcept's grid sampling hash function.

    Parameters
    ----------
    coord_int : np.ndarray, shape (N, D), dtype int64
        Integer grid coordinates.

    Returns
    -------
    np.ndarray, shape (N,), dtype int64
        Hash values.
    """
    # FNV-1a parameters (64-bit)
    FNV_OFFSET = np.int64(0x811C9DC5)
    FNV_PRIME = np.int64(0x01000193)

    hashes = np.full(coord_int.shape[0], FNV_OFFSET, dtype=np.int64)
    for d in range(coord_int.shape[1]):
        hashes = np.bitwise_xor(hashes, coord_int[:, d].astype(np.int64))
        hashes = (hashes * FNV_PRIME).astype(np.int64)
    return hashes


def _grid_sample(
    coord: np.ndarray,
    feat: np.ndarray,
    grid_size: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Voxel grid sampling — keeps one representative point per voxel cell.

    Matches Pointcept's GridSample transform used at test time.

    Parameters
    ----------
    coord : np.ndarray, shape (N, 3), dtype float32
        Point coordinates (already centered).
    feat : np.ndarray, shape (N, C), dtype float32
        Point features (normalized color).
    grid_size : float
        Voxel edge length in world units.

    Returns
    -------
    sampled_coord : np.ndarray, shape (M, 3)
        Coordinates of representative voxel points.
    sampled_feat : np.ndarray, shape (M, C)
        Features of representative voxel points.
    grid_coord : np.ndarray, shape (M, 3), dtype int64
        Integer voxel grid coordinates.
    inverse_indices : np.ndarray, shape (N,), dtype int64
        Maps each original point to its voxel representative index.
        Used for upsampling predictions back to original resolution.
    """
    # Quantize to grid
    grid_coord = np.floor(coord / grid_size).astype(np.int64)

    # Shift to non-negative
    min_coord = grid_coord.min(axis=0)
    grid_coord -= min_coord

    # Hash each voxel coordinate
    hashes = _fnv_hash(grid_coord)

    # Find unique voxels (first occurrence = representative point)
    _, unique_idx, inverse_indices = np.unique(
        hashes, return_index=True, return_inverse=True
    )

    # Sort unique indices for deterministic output
    sort_order = np.argsort(unique_idx)
    unique_idx_sorted = unique_idx[sort_order]

    # Build reverse mapping: old inverse -> new sorted position
    reverse_map = np.empty(len(sort_order), dtype=np.int64)
    reverse_map[sort_order] = np.arange(len(sort_order), dtype=np.int64)
    inverse_indices = reverse_map[inverse_indices]

    sampled_coord = coord[unique_idx_sorted]
    sampled_feat = feat[unique_idx_sorted]
    sampled_grid_coord = grid_coord[unique_idx_sorted]

    return sampled_coord, sampled_feat, sampled_grid_coord, inverse_indices


def preprocess_for_ptv3(
    xyz: np.ndarray,
    rgb: np.ndarray,
    grid_size: float = 0.02,
) -> dict:
    """Full preprocessing pipeline for PTv3 inference.

    Replicates Pointcept's test-time transforms:
        1. NormalizeColor: uint8 -> float [0, 1]
        2. CenterShift: subtract coordinate mean
        3. GridSample: voxelize with FNV hash deduplication

    Parameters
    ----------
    xyz : np.ndarray, shape (N, 3)
        Original point coordinates.
    rgb : np.ndarray, shape (N, 3), dtype uint8
        Original per-point RGB colors.
    grid_size : float
        Voxel grid size for downsampling.

    Returns
    -------
    dict with keys:
        "coord": torch.Tensor, shape (M, 3) — voxel representative coordinates
        "grid_coord": torch.Tensor, shape (M, 3) — integer grid coordinates
        "feat": torch.Tensor, shape (M, 3) — normalized color features
        "offset": torch.Tensor, shape (1,) — batch offset [M] (single batch)
        "inverse_indices": np.ndarray, shape (N,) — maps original points to voxels
        "original_count": int — number of original points (N)
        "voxel_count": int — number of voxels (M)
    """
    N = xyz.shape[0]
    logger.info("Preprocessing %d points (grid_size=%.4f)...", N, grid_size)

    # 1. Normalize color
    feat = _normalize_color(rgb)

    # 2. Center-shift coordinates
    coord, shift = _center_shift(xyz.astype(np.float32))

    # 3. Grid sample (voxelize)
    sampled_coord, sampled_feat, grid_coord, inverse_indices = _grid_sample(
        coord, feat, grid_size=grid_size
    )

    M = sampled_coord.shape[0]
    logger.info(
        "Voxelized: %d -> %d points (%.1f%% reduction).",
        N, M, 100.0 * (1.0 - M / max(N, 1)),
    )

    # Convert to torch tensors (CPU — model will move to GPU)
    return {
        "coord": torch.from_numpy(sampled_coord).float(),
        "grid_coord": torch.from_numpy(grid_coord).int(),
        "feat": torch.from_numpy(sampled_feat).float(),
        "offset": torch.tensor([M], dtype=torch.int32),
        "inverse_indices": inverse_indices,
        "original_count": N,
        "voxel_count": M,
    }
