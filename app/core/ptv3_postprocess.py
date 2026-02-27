"""Post-processing for PTv3 predictions: upsampling and KNN smoothing.

Handles the mapping from voxel-level predictions back to original point
resolution, and applies KNN-based label smoothing for low-confidence points.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.special import softmax

from app.core.fusion import propagate_labels_knn

logger = logging.getLogger(__name__)

# Sentinel value for unlabelled points.
UNLABELLED: int = -1


def upsample_predictions(
    voxel_preds: np.ndarray,
    voxel_logits: np.ndarray,
    inverse_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map voxel-level predictions back to original point resolution.

    Each original point inherits the prediction of its voxel representative.

    Parameters
    ----------
    voxel_preds : np.ndarray, shape (M,), dtype int32
        Class predictions for each voxel.
    voxel_logits : np.ndarray, shape (M, C), dtype float32
        Raw logits for each voxel.
    inverse_indices : np.ndarray, shape (N,), dtype int64
        Maps each original point to its voxel index.

    Returns
    -------
    labels : np.ndarray, shape (N,), dtype int32
        Class prediction for each original point.
    confidences : np.ndarray, shape (N,), dtype float32
        Confidence (max softmax probability) for each original point.
    """
    N = inverse_indices.shape[0]

    # Upsample: each point gets its voxel's prediction
    labels = voxel_preds[inverse_indices].astype(np.int32)

    # Compute per-voxel confidence as max softmax probability
    voxel_probs = softmax(voxel_logits, axis=1)  # (M, C)
    voxel_confidences = voxel_probs.max(axis=1).astype(np.float32)  # (M,)

    # Upsample confidences
    confidences = voxel_confidences[inverse_indices]

    logger.info(
        "Upsampled %d voxel predictions to %d original points. "
        "Confidence range: [%.3f, %.3f], mean: %.3f",
        voxel_preds.shape[0], N,
        float(confidences.min()), float(confidences.max()),
        float(confidences.mean()),
    )

    return labels, confidences


def apply_knn_smoothing(
    xyz: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    confidence_threshold: float = 0.3,
    k: int = 5,
    min_agreement: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Mark low-confidence points as unlabelled and fill via KNN propagation.

    Points below ``confidence_threshold`` are marked as unlabelled (-1),
    then ``propagate_labels_knn`` from the fusion module fills them using
    spatial majority voting.

    Parameters
    ----------
    xyz : np.ndarray, shape (N, 3)
        Point coordinates.
    labels : np.ndarray, shape (N,), dtype int32
        Per-point class labels (will be modified in-place).
    confidences : np.ndarray, shape (N,), dtype float32
        Per-point confidence scores.
    confidence_threshold : float
        Points below this confidence are marked unlabelled for KNN fill.
    k : int
        Number of nearest neighbours for KNN propagation.
    min_agreement : int
        Minimum neighbour agreement for KNN propagation.

    Returns
    -------
    labels : np.ndarray, shape (N,), dtype int32
        Smoothed labels.
    confidences : np.ndarray, shape (N,), dtype float32
        Original confidences (unchanged).
    """
    # Mark low-confidence points as unlabelled
    low_conf_mask = confidences < confidence_threshold
    n_low_conf = int(low_conf_mask.sum())

    if n_low_conf > 0:
        logger.info(
            "Marking %d / %d points as unlabelled (confidence < %.2f).",
            n_low_conf, labels.shape[0], confidence_threshold,
        )
        labels[low_conf_mask] = UNLABELLED

        # Propagate labels to fill unlabelled points
        labels = propagate_labels_knn(
            xyz=xyz,
            labels=labels,
            k=k,
            min_agreement=min_agreement,
        )
    else:
        logger.info("All points above confidence threshold — no KNN smoothing needed.")

    return labels, confidences
