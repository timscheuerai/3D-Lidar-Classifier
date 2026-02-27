"""Tests for KNN propagation and label smoothing.

The old projection and multi-view fusion tests were removed with the switch
from SAM2+CLIP 2D->3D lifting to direct PTv3 3D inference.
"""

import numpy as np
import pytest

from app.core.fusion import propagate_labels_knn


# ---------------------------------------------------------------------------
# KNN propagation tests
# ---------------------------------------------------------------------------

class TestKNNPropagation:
    """Tests for batch scipy-based KNN propagation."""

    def test_propagates_to_nearby_unlabelled(self):
        """Unlabelled points near labelled ones get the majority label."""
        xyz = np.array([
            [0.0, 0.0, 0.0],  # labelled: 1
            [0.1, 0.0, 0.0],  # labelled: 1
            [0.2, 0.0, 0.0],  # labelled: 1
            [0.05, 0.0, 0.0],  # unlabelled — should get label 1
        ])
        labels = np.array([1, 1, 1, -1], dtype=np.int32)

        result = propagate_labels_knn(xyz, labels, k=3, min_agreement=2)
        assert result[3] == 1

    def test_no_propagation_without_agreement(self):
        """With mixed neighbours and high min_agreement, don't propagate."""
        xyz = np.array([
            [0.0, 0.0, 0.0],  # label 1
            [1.0, 0.0, 0.0],  # label 2
            [2.0, 0.0, 0.0],  # label 3
            [0.5, 0.0, 0.0],  # unlabelled
        ])
        labels = np.array([1, 2, 3, -1], dtype=np.int32)

        result = propagate_labels_knn(xyz, labels, k=3, min_agreement=3)
        assert result[3] == -1  # no 3/3 agreement

    def test_all_labelled_noop(self):
        """If all points are already labelled, nothing changes."""
        xyz = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float64)
        labels = np.array([1, 2], dtype=np.int32)

        result = propagate_labels_knn(xyz, labels.copy(), k=1, min_agreement=1)
        np.testing.assert_array_equal(result, [1, 2])

    def test_propagation_with_large_label_range(self):
        """KNN propagation should work with ScanNet200-range labels (0-199)."""
        xyz = np.array([
            [0.0, 0.0, 0.0],  # label 150
            [0.1, 0.0, 0.0],  # label 150
            [0.2, 0.0, 0.0],  # label 150
            [0.05, 0.0, 0.0],  # unlabelled
        ])
        labels = np.array([150, 150, 150, -1], dtype=np.int32)

        result = propagate_labels_knn(xyz, labels, k=3, min_agreement=2)
        assert result[3] == 150

    def test_invalid_min_agreement_raises(self):
        """min_agreement outside [1, k] should raise ValueError."""
        xyz = np.array([[0, 0, 0]], dtype=np.float64)
        labels = np.array([1], dtype=np.int32)

        with pytest.raises(ValueError):
            propagate_labels_knn(xyz, labels, k=3, min_agreement=0)

        with pytest.raises(ValueError):
            propagate_labels_knn(xyz, labels, k=3, min_agreement=4)

    def test_no_labelled_points_returns_unchanged(self):
        """If no points are labelled, return unchanged labels."""
        xyz = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float64)
        labels = np.array([-1, -1], dtype=np.int32)

        result = propagate_labels_knn(xyz, labels, k=1, min_agreement=1)
        np.testing.assert_array_equal(result, [-1, -1])
