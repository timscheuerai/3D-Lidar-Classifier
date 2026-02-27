"""Integration tests for the PTv3 pipeline.

CUDA-gated: tests requiring PTv3 inference are skipped without a CUDA GPU.
Preprocessing and postprocessing tests run on CPU.
"""

import numpy as np
import pytest
import torch

from app.core.ptv3_preprocessor import preprocess_for_ptv3
from app.core.ptv3_postprocess import apply_knn_smoothing, upsample_predictions


# Mark for tests that need CUDA
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="PTv3 requires CUDA GPU"
)


class TestUpsamplePredictions:
    """Tests for voxel -> original resolution upsampling."""

    def test_basic_upsampling(self):
        """Each original point should get its voxel's prediction."""
        # 3 voxels, 6 original points
        voxel_preds = np.array([0, 5, 10], dtype=np.int32)
        voxel_logits = np.zeros((3, 200), dtype=np.float32)
        # Set high logit for predicted class
        voxel_logits[0, 0] = 10.0
        voxel_logits[1, 5] = 10.0
        voxel_logits[2, 10] = 10.0

        # Points 0,1 -> voxel 0; points 2,3 -> voxel 1; points 4,5 -> voxel 2
        inverse_indices = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)

        labels, confidences = upsample_predictions(
            voxel_preds, voxel_logits, inverse_indices
        )

        assert labels.shape == (6,)
        assert labels[0] == 0
        assert labels[1] == 0
        assert labels[2] == 5
        assert labels[3] == 5
        assert labels[4] == 10
        assert labels[5] == 10
        assert confidences.shape == (6,)
        assert all(c > 0 for c in confidences)

    def test_confidence_from_softmax(self):
        """Confidence should be the max softmax probability."""
        voxel_preds = np.array([0], dtype=np.int32)
        voxel_logits = np.zeros((1, 200), dtype=np.float32)
        voxel_logits[0, 0] = 100.0  # very dominant -> confidence ~1.0

        inverse_indices = np.array([0], dtype=np.int64)

        labels, confidences = upsample_predictions(
            voxel_preds, voxel_logits, inverse_indices
        )

        assert confidences[0] > 0.99

    def test_shape_preservation(self):
        """Output should have same length as inverse_indices."""
        M = 10
        N = 50
        voxel_preds = np.zeros(M, dtype=np.int32)
        voxel_logits = np.zeros((M, 200), dtype=np.float32)
        inverse_indices = np.random.randint(0, M, N, dtype=np.int64)

        labels, confidences = upsample_predictions(
            voxel_preds, voxel_logits, inverse_indices
        )

        assert labels.shape == (N,)
        assert confidences.shape == (N,)


class TestKNNSmoothing:
    """Tests for KNN-based label smoothing."""

    def test_low_confidence_gets_replaced(self):
        """Points below confidence threshold should get KNN-propagated labels."""
        xyz = np.array([
            [0.0, 0.0, 0.0],   # high confidence, label 1
            [0.1, 0.0, 0.0],   # high confidence, label 1
            [0.2, 0.0, 0.0],   # high confidence, label 1
            [0.05, 0.0, 0.0],  # LOW confidence, label 1 -> should keep via KNN
        ])
        labels = np.array([1, 1, 1, 1], dtype=np.int32)
        confidences = np.array([0.9, 0.8, 0.9, 0.1], dtype=np.float32)

        result_labels, result_confs = apply_knn_smoothing(
            xyz, labels, confidences,
            confidence_threshold=0.3, k=3, min_agreement=2
        )

        # Point 3 had low confidence, was marked unlabelled, then KNN filled it
        assert result_labels[3] == 1

    def test_all_high_confidence_unchanged(self):
        """If all points are high confidence, nothing should change."""
        xyz = np.random.randn(10, 3)
        labels = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1], dtype=np.int32)
        confidences = np.full(10, 0.9, dtype=np.float32)

        result_labels, _ = apply_knn_smoothing(
            xyz, labels.copy(), confidences,
            confidence_threshold=0.3
        )

        np.testing.assert_array_equal(result_labels, labels)

    def test_confidence_not_modified(self):
        """Original confidences should not be modified."""
        xyz = np.random.randn(5, 3)
        labels = np.zeros(5, dtype=np.int32)
        confidences = np.array([0.9, 0.8, 0.7, 0.1, 0.05], dtype=np.float32)
        original_confs = confidences.copy()

        _, result_confs = apply_knn_smoothing(
            xyz, labels, confidences, confidence_threshold=0.3
        )

        np.testing.assert_array_equal(result_confs, original_confs)


class TestPreprocessAndUpsampleRoundTrip:
    """Test that preprocess -> fake predict -> upsample gives valid results."""

    def test_roundtrip(self):
        """Every original point should get a valid label after round-trip."""
        N = 500
        xyz = np.random.randn(N, 3).astype(np.float64) * 5.0
        rgb = np.random.randint(0, 256, (N, 3), dtype=np.uint8)

        # Preprocess
        result = preprocess_for_ptv3(xyz, rgb, grid_size=0.5)
        M = result["voxel_count"]

        # Fake predictions (all class 0)
        voxel_preds = np.zeros(M, dtype=np.int32)
        voxel_logits = np.zeros((M, 200), dtype=np.float32)
        voxel_logits[:, 0] = 10.0

        # Upsample
        labels, confidences = upsample_predictions(
            voxel_preds, voxel_logits, result["inverse_indices"]
        )

        assert labels.shape == (N,)
        assert confidences.shape == (N,)
        assert all(labels == 0)
        assert all(confidences > 0)


@requires_cuda
class TestPTv3InferenceCUDA:
    """Integration tests requiring CUDA GPU.

    Skipped when CUDA is not available.
    """

    def test_model_loads_and_predicts(self):
        """PTv3 model should load and produce valid predictions."""
        from app.core.ptv3_model import PTv3Segmenter

        # Create a small synthetic point cloud
        N = 1000
        xyz = np.random.randn(N, 3).astype(np.float64) * 2.0
        rgb = np.random.randint(0, 256, (N, 3), dtype=np.uint8)

        input_dict = preprocess_for_ptv3(xyz, rgb, grid_size=0.1)

        segmenter = PTv3Segmenter()
        class_indices, logits = segmenter.predict(input_dict)

        M = input_dict["voxel_count"]
        assert class_indices.shape == (M,)
        assert logits.shape == (M, 200)
        assert class_indices.min() >= 0
        assert class_indices.max() < 200
