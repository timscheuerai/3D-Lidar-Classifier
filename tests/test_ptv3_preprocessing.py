"""Tests for PTv3 preprocessing: grid sampling, normalization, inverse reconstruction.

All tests are pure numpy/torch-cpu — no CUDA required.
"""

import numpy as np
import pytest
import torch

from app.core.ptv3_preprocessor import (
    _center_shift,
    _fnv_hash,
    _grid_sample,
    _normalize_color,
    preprocess_for_ptv3,
)


class TestNormalizeColor:
    """Tests for color normalization."""

    def test_basic_normalization(self):
        """uint8 [0, 255] should become float32 [0, 1]."""
        rgb = np.array([[0, 128, 255], [255, 0, 128]], dtype=np.uint8)
        result = _normalize_color(rgb)
        assert result.dtype == np.float32
        assert result[0, 0] == pytest.approx(0.0)
        assert result[0, 1] == pytest.approx(128 / 255, abs=1e-5)
        assert result[0, 2] == pytest.approx(1.0)

    def test_output_range(self):
        """All values should be in [0, 1]."""
        rgb = np.random.randint(0, 256, (1000, 3), dtype=np.uint8)
        result = _normalize_color(rgb)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_shape_preserved(self):
        """Output shape should match input."""
        rgb = np.zeros((50, 3), dtype=np.uint8)
        result = _normalize_color(rgb)
        assert result.shape == (50, 3)


class TestCenterShift:
    """Tests for coordinate centering."""

    def test_centered_mean_is_zero(self):
        """After centering, the mean should be approximately zero."""
        coord = np.array([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]], dtype=np.float32)
        centered, shift = _center_shift(coord)
        np.testing.assert_allclose(centered.mean(axis=0), [0, 0, 0], atol=1e-5)

    def test_shift_is_original_mean(self):
        """The returned shift should be the original mean."""
        coord = np.array([[10.0, 20.0, 30.0], [30.0, 40.0, 50.0]], dtype=np.float32)
        centered, shift = _center_shift(coord)
        np.testing.assert_allclose(shift, [20.0, 30.0, 40.0], atol=1e-5)

    def test_output_dtype(self):
        """Output should be float32."""
        coord = np.array([[1, 2, 3]], dtype=np.float64)
        centered, shift = _center_shift(coord)
        assert centered.dtype == np.float32
        assert shift.dtype == np.float32


class TestFNVHash:
    """Tests for FNV-1a hash."""

    def test_same_coord_same_hash(self):
        """Identical coordinates should produce identical hashes."""
        coords = np.array([[1, 2, 3], [1, 2, 3]], dtype=np.int64)
        hashes = _fnv_hash(coords)
        assert hashes[0] == hashes[1]

    def test_different_coord_different_hash(self):
        """Different coordinates should (almost certainly) produce different hashes."""
        coords = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.int64)
        hashes = _fnv_hash(coords)
        assert len(set(hashes)) == 3

    def test_output_shape(self):
        """Output should have one hash per input row."""
        coords = np.random.randint(0, 100, (50, 3), dtype=np.int64)
        hashes = _fnv_hash(coords)
        assert hashes.shape == (50,)


class TestGridSample:
    """Tests for voxel grid sampling."""

    def test_reduction(self):
        """Grid sampling should reduce the number of points."""
        # Create points that span multiple voxels
        coord = np.array([
            [0.0, 0.0, 0.0],
            [0.001, 0.001, 0.001],  # same voxel as first
            [1.0, 1.0, 1.0],        # different voxel
        ], dtype=np.float32)
        feat = np.ones((3, 3), dtype=np.float32)

        sampled_coord, sampled_feat, grid_coord, inv = _grid_sample(
            coord, feat, grid_size=0.02
        )

        # Two points in same voxel -> should reduce to 2 voxels
        assert sampled_coord.shape[0] == 2
        assert inv.shape[0] == 3  # one mapping per original point

    def test_inverse_indices_valid(self):
        """Inverse indices should map back correctly."""
        N = 100
        coord = np.random.randn(N, 3).astype(np.float32)
        feat = np.random.rand(N, 3).astype(np.float32)

        sampled_coord, sampled_feat, grid_coord, inv = _grid_sample(
            coord, feat, grid_size=0.5  # large grid for more collisions
        )

        M = sampled_coord.shape[0]
        assert M <= N
        assert inv.shape == (N,)
        assert inv.min() >= 0
        assert inv.max() < M

    def test_single_point(self):
        """Single point should produce single voxel."""
        coord = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        feat = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)

        sampled_coord, sampled_feat, grid_coord, inv = _grid_sample(
            coord, feat, grid_size=0.02
        )

        assert sampled_coord.shape[0] == 1
        assert inv[0] == 0

    def test_identical_points_collapse(self):
        """Identical points should collapse to one voxel."""
        coord = np.tile([1.0, 2.0, 3.0], (10, 1)).astype(np.float32)
        feat = np.ones((10, 3), dtype=np.float32)

        sampled_coord, sampled_feat, grid_coord, inv = _grid_sample(
            coord, feat, grid_size=0.02
        )

        assert sampled_coord.shape[0] == 1
        np.testing.assert_array_equal(inv, np.zeros(10, dtype=np.int64))


class TestPreprocessForPTv3:
    """Tests for the full preprocessing pipeline."""

    def test_output_keys(self):
        """Output dict should contain all required keys."""
        xyz = np.random.randn(100, 3).astype(np.float64)
        rgb = np.random.randint(0, 256, (100, 3), dtype=np.uint8)

        result = preprocess_for_ptv3(xyz, rgb, grid_size=0.5)

        assert "coord" in result
        assert "grid_coord" in result
        assert "feat" in result
        assert "offset" in result
        assert "inverse_indices" in result
        assert "original_count" in result
        assert "voxel_count" in result

    def test_output_types(self):
        """Tensors should be torch, indices should be numpy."""
        xyz = np.random.randn(50, 3).astype(np.float64)
        rgb = np.random.randint(0, 256, (50, 3), dtype=np.uint8)

        result = preprocess_for_ptv3(xyz, rgb, grid_size=0.5)

        assert isinstance(result["coord"], torch.Tensor)
        assert isinstance(result["grid_coord"], torch.Tensor)
        assert isinstance(result["feat"], torch.Tensor)
        assert isinstance(result["offset"], torch.Tensor)
        assert isinstance(result["inverse_indices"], np.ndarray)

    def test_coord_is_centered(self):
        """Coord tensor should be approximately centered at origin."""
        xyz = np.random.randn(200, 3).astype(np.float64) + 100.0  # offset far from origin
        rgb = np.random.randint(0, 256, (200, 3), dtype=np.uint8)

        result = preprocess_for_ptv3(xyz, rgb, grid_size=0.5)

        coord_mean = result["coord"].mean(dim=0).numpy()
        # After centering + voxelization, mean won't be exactly 0
        # but should be much closer to 0 than to 100
        assert abs(coord_mean[0]) < 10.0

    def test_feat_range(self):
        """Feature values should be in [0, 1] (normalized color)."""
        xyz = np.random.randn(50, 3).astype(np.float64)
        rgb = np.random.randint(0, 256, (50, 3), dtype=np.uint8)

        result = preprocess_for_ptv3(xyz, rgb, grid_size=0.5)

        assert result["feat"].min().item() >= 0.0
        assert result["feat"].max().item() <= 1.0

    def test_offset_is_voxel_count(self):
        """Offset should equal the number of voxel points."""
        xyz = np.random.randn(50, 3).astype(np.float64)
        rgb = np.random.randint(0, 256, (50, 3), dtype=np.uint8)

        result = preprocess_for_ptv3(xyz, rgb, grid_size=0.5)

        assert result["offset"].item() == result["voxel_count"]
        assert result["coord"].shape[0] == result["voxel_count"]

    def test_inverse_reconstruction(self):
        """Using inverse indices, every original point should map to a valid voxel."""
        N = 200
        xyz = np.random.randn(N, 3).astype(np.float64)
        rgb = np.random.randint(0, 256, (N, 3), dtype=np.uint8)

        result = preprocess_for_ptv3(xyz, rgb, grid_size=0.1)

        inv = result["inverse_indices"]
        M = result["voxel_count"]

        assert inv.shape == (N,)
        assert inv.min() >= 0
        assert inv.max() < M

        # If we create fake predictions for voxels and upsample,
        # every point should get a prediction
        fake_preds = np.arange(M, dtype=np.int32)
        upsampled = fake_preds[inv]
        assert upsampled.shape == (N,)
